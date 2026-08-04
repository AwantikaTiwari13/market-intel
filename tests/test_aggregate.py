"""Tests for Stage 4 aggregation & bootstrap CIs (offline)."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from market_intel.aggregate import (
    COLUMN_ORDER,
    AggregateConfig,
    Aggregator,
    aggregate_dataset,
)


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "tweet_id": [1, 2, 3, 4, 5, 6],
            "ist_hour": [9, 9, 9, 10, 10, 10],
            "collected_query": ["#nifty50", "#nifty50", "#nifty50",
                                "#banknifty", "#banknifty", "#banknifty"],
            "cashtags": [["NIFTY"], ["nifty", "RELIANCE"], [], ["BANKNIFTY"], [], ["TCS"]],
            "sentiment_score": [0.6, -0.4, 0.1, 0.5, -0.2, 0.0],
            "weighted_sentiment": [1.2, -0.8, 0.2, 1.0, -0.4, 0.0],
            "engagement_weight": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            "sentiment_label": ["positive", "negative", "positive",
                                "positive", "negative", "neutral"],
        }
    )


@pytest.fixture()
def agg() -> Aggregator:
    return Aggregator(AggregateConfig(bootstrap_iterations=500, seed=42))


# --------------------------- dimensions & schema --------------------------- #

def test_all_dimensions_present(agg: Aggregator) -> None:
    out = agg.run_frame(_frame())
    assert set(out["dimension"].unique().to_list()) == {"ist_hour", "collected_query", "cashtag"}
    assert out.columns == COLUMN_ORDER


def test_counts_and_ratios(agg: Aggregator) -> None:
    out = agg.run_frame(_frame())
    hour9 = out.filter((pl.col("dimension") == "ist_hour") & (pl.col("group") == "9")).row(0, named=True)
    assert hour9["tweet_count"] == 3
    assert hour9["positive_count"] == 2 and hour9["negative_count"] == 1
    assert hour9["positive_ratio"] == pytest.approx(2 / 3, abs=1e-6)
    assert hour9["negative_ratio"] == pytest.approx(1 / 3, abs=1e-6)
    assert hour9["mean_sentiment"] == pytest.approx((0.6 - 0.4 + 0.1) / 3, abs=1e-6)


# --------------------------- cashtag explode ------------------------------- #

def test_cashtag_explode_and_uppercase(agg: Aggregator) -> None:
    out = agg.run_frame(_frame()).filter(pl.col("dimension") == "cashtag")
    groups = set(out["group"].to_list())
    # tweet 2 has [nifty, RELIANCE] -> both counted, nifty upper-cased & merged with NIFTY
    assert {"NIFTY", "RELIANCE", "BANKNIFTY", "TCS"}.issubset(groups)
    nifty = out.filter(pl.col("group") == "NIFTY").row(0, named=True)
    assert nifty["tweet_count"] == 2          # tweet 1 (NIFTY) + tweet 2 (nifty)


def test_empty_cashtags_excluded(agg: Aggregator) -> None:
    out = agg.run_frame(_frame()).filter(pl.col("dimension") == "cashtag")
    total_cashtag_rows = out["tweet_count"].sum()
    # 4 tweets carry cashtags; tweet 2 carries two -> 5 (ticker, tweet) pairs
    assert total_cashtag_rows == 5


# --------------------------- bootstrap CI ---------------------------------- #

def test_ci_brackets_mean(agg: Aggregator) -> None:
    out = agg.run_frame(_frame())
    for row in out.iter_rows(named=True):
        if row["tweet_count"] >= 2:
            assert row["ci_lower"] <= row["mean_weighted_sentiment"] <= row["ci_upper"]


def test_ci_reproducible(agg: Aggregator) -> None:
    a = agg.run_frame(_frame())
    b = Aggregator(AggregateConfig(bootstrap_iterations=500, seed=42)).run_frame(_frame())
    assert a["ci_lower"].to_list() == b["ci_lower"].to_list()
    assert a["ci_upper"].to_list() == b["ci_upper"].to_list()


def test_single_value_ci_collapses(agg: Aggregator) -> None:
    lo, hi = agg.bootstrap_ci(np.array([0.7]), "cashtag:TCS")
    assert lo == hi == pytest.approx(0.7)


def test_zero_iterations_uses_point_mean() -> None:
    agg = Aggregator(AggregateConfig(bootstrap_iterations=0))
    lo, hi = agg.bootstrap_ci(np.array([0.2, 0.4, 0.6]), "x:y")
    assert lo == hi == pytest.approx(0.4)


# --------------------------- validation & IO ------------------------------- #

def test_missing_columns_raise() -> None:
    bad = pl.DataFrame({"ist_hour": [1], "collected_query": ["#x"]})
    with pytest.raises(KeyError):
        Aggregator(AggregateConfig()).run_frame(bad)


def test_end_to_end_writes_output(tmp_path) -> None:
    src = tmp_path / "sentiment.parquet"
    _frame().write_parquet(src)
    out = tmp_path / "aggregated.parquet"
    aggregate_dataset(src, out, AggregateConfig(bootstrap_iterations=200))
    assert out.exists()
    back = pl.read_parquet(out)
    assert back.columns == COLUMN_ORDER
    assert back.height > 0
