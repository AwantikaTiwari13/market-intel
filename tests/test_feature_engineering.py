"""Tests for Stage 2 feature engineering (offline, in-memory frames)."""
from __future__ import annotations

import polars as pl
import pytest

from market_intel.feature_engineering import (
    GLOBAL_SCOPE,
    NEW_COLUMNS,
    FeatureConfig,
    FeatureEngineer,
    engineer_features,
)


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "tweet_id": [1, 2, 3, 4],
            "text_tfidf": [
                "buy $reliance nifty breakout",
                "sell nifty banknifty short",
                "buy $reliance ce fno",
                "banknifty expiry pe",
            ],
            "collected_query": ["#nifty50", "#nifty50", "#banknifty", "#banknifty"],
        }
    )


@pytest.fixture()
def eng() -> FeatureEngineer:
    return FeatureEngineer(FeatureConfig(top_n=10, per_doc_top_k=3))


def test_vocabulary_and_avg_length(eng: FeatureEngineer) -> None:
    res = eng.run_frame(_frame())
    # distinct tokens across the 4 docs
    assert res.vocabulary_size == 11
    # doc lengths 4,4,4,3 -> mean 3.75
    assert res.avg_doc_length == pytest.approx(3.75)
    assert res.n_docs == 4


def test_cashtag_token_preserved_in_vocab(eng: FeatureEngineer) -> None:
    res = eng.run_frame(_frame())
    terms = set(res.top_terms["term"].to_list())
    assert "$reliance" in terms          # not split into 'reliance'
    assert "reliance" not in terms


def test_per_document_feature_columns(eng: FeatureEngineer) -> None:
    res = eng.run_frame(_frame())
    feats = res.features
    for col in NEW_COLUMNS:
        assert col in feats.columns
    # doc_length matches token counts
    assert feats["doc_length"].to_list() == [4, 4, 4, 3]
    # nnz never exceeds doc_length; sums are positive
    assert all(n <= d for n, d in zip(feats["tfidf_nnz"], feats["doc_length"]))
    assert all(s > 0 for s in feats["tfidf_sum"])
    # per-doc top terms are non-empty and drawn from the doc's own tokens
    row0 = feats.row(0, named=True)
    assert row0["tfidf_top_terms"]
    assert set(row0["tfidf_top_terms"]).issubset(set(row0["text_tfidf"].split()))


def test_existing_columns_preserved(eng: FeatureEngineer) -> None:
    df = _frame()
    feats = eng.run_frame(df).features
    for col in df.columns:
        assert col in feats.columns
    assert feats.height == df.height


def test_global_and_grouped_top_terms(eng: FeatureEngineer) -> None:
    tt = eng.run_frame(_frame()).top_terms
    scopes = set(tt["scope"].to_list())
    assert GLOBAL_SCOPE in scopes
    assert {"#nifty50", "#banknifty"}.issubset(scopes)
    # ranks within a scope start at 1 and increase
    g = tt.filter(pl.col("scope") == GLOBAL_SCOPE).sort("rank")
    assert g["rank"].to_list()[0] == 1
    # a term only in the #banknifty group shouldn't outrank in the other group
    bnf_terms = set(tt.filter(pl.col("scope") == "#banknifty")["term"].to_list())
    assert "expiry" in bnf_terms


def test_score_is_descending_within_scope(eng: FeatureEngineer) -> None:
    tt = eng.run_frame(_frame()).top_terms
    g = tt.filter(pl.col("scope") == GLOBAL_SCOPE).sort("rank")
    scores = g["score"].to_list()
    assert scores == sorted(scores, reverse=True)


def test_missing_text_column_raises() -> None:
    eng = FeatureEngineer(FeatureConfig(text_column="does_not_exist"))
    with pytest.raises(KeyError):
        eng.run_frame(_frame())


def test_end_to_end_writes_outputs(tmp_path) -> None:
    src = tmp_path / "preprocessed.parquet"
    _frame().write_parquet(src)
    out = tmp_path / "features.parquet"
    csv = tmp_path / "top_terms.csv"
    res = engineer_features(src, out, csv)
    assert out.exists() and csv.exists()
    back = pl.read_parquet(out)
    assert back.height == 4 and "tfidf_sum" in back.columns
    csv_df = pl.read_csv(csv)
    assert set(csv_df.columns) == {"scope", "rank", "term", "score", "doc_freq"}
    assert res.vocabulary_size == 11
