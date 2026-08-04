"""Tests for Stage 1 finance-aware preprocessing.

Runs offline against synthetic text; no network or acquisition dependency.
"""
from __future__ import annotations

from datetime import datetime, timezone

import polars as pl
import pytest

from market_intel.preprocess import (
    PreprocessConfig,
    Preprocessor,
    build_stopwords,
    load_finance_terms,
    preprocess_text,
)


@pytest.fixture(scope="module")
def pre() -> Preprocessor:
    cfg = PreprocessConfig()
    finance = load_finance_terms(cfg.finance_terms_path)
    stopwords = build_stopwords(cfg.stopwords_path, finance)
    return Preprocessor(cfg, finance, stopwords)


# --------------------------- entity handling ------------------------------- #

def test_urls_replaced_and_counted(pre: Preprocessor) -> None:
    r = pre.process_text("Nifty view here https://t.co/abc123 great setup")
    assert r.n_urls == 1
    assert "<URL>" in r.text_sentiment
    assert "t.co" not in r.text_tfidf          # link stripped from tokens
    assert "<url>" not in r.tokens             # placeholder not a token


def test_mentions_replaced_and_counted(pre: Preprocessor) -> None:
    r = pre.process_text("thanks @zerodhaonline for the fill")
    assert r.n_mentions == 1
    assert "<USER>" in r.text_sentiment
    assert "zerodhaonline" not in r.text_tfidf
    assert "<user>" not in r.tokens


# --------------------------- cashtags -------------------------------------- #

def test_cashtag_preserved_and_canonicalised(pre: Preprocessor) -> None:
    r = pre.process_text("buy $reliance and $bnf today")
    assert r.n_cashtags == 2
    assert "$RELIANCE" in r.text_sentiment       # uppercased, faithful
    assert "$BANKNIFTY" in r.text_sentiment       # ticker alias applied
    assert "$reliance" in r.tokens                # separable token, $ kept
    assert "$banknifty" in r.tokens
    assert "reliance" not in r.tokens             # not merged with the plain word


# --------------------------- hashtags -------------------------------------- #

def test_hashtag_split(pre: Preprocessor) -> None:
    r = pre.process_text("watching #BankNifty closely")
    assert r.n_hashtags == 1
    for expected in ("banknifty", "bank", "nifty"):
        assert expected in r.tokens


def test_concatenated_hashtag_greedy_split(pre: Preprocessor) -> None:
    r = pre.process_text("#stockstowatch tomorrow")
    assert "stockstowatch" in r.tokens
    assert "watch" in r.tokens                    # dictionary-segmented


def test_abbreviation_hashtag_not_split(pre: Preprocessor) -> None:
    r = pre.process_text("new #ATH printed")
    assert "ath" in r.tokens
    assert "at" not in r.tokens and "h" not in r.tokens


# --------------------------- finance abbreviations ------------------------- #

def test_fno_canonicalised_and_intact(pre: Preprocessor) -> None:
    r = pre.process_text("F&O ban list updated")
    assert "FNO" in r.text_sentiment              # & would otherwise shatter it
    assert "fno" in r.tokens
    assert "f" not in r.tokens and "o" not in r.tokens


def test_options_abbreviations_preserved(pre: Preprocessor) -> None:
    r = pre.process_text("sold CE bought PE, SL hit at CMP")
    for tok in ("ce", "pe", "sl", "cmp"):
        assert tok in r.tokens


# --------------------------- emoji ----------------------------------------- #

def test_emoji_preserved_for_sentiment_demojized_for_tfidf(pre: Preprocessor) -> None:
    r = pre.process_text("to the moon 🚀 gap up 📈")
    assert "🚀" in r.text_sentiment               # raw glyph kept for VADER
    assert "🚀" in r.emoji_list and "📈" in r.emoji_list
    assert "rocket" in r.tokens                   # demojized word in tokens
    assert "🚀" not in r.text_tfidf               # no raw emoji in token stream


# --------------------------- hinglish / devanagari ------------------------- #

def test_devanagari_preserved(pre: Preprocessor) -> None:
    r = pre.process_text("बैंक निफ्टी में तेजी")
    assert "निफ्टी" in r.text_sentiment
    assert "निफ्टी" in r.tokens                    # Devanagari survives tokenisation


# --------------------------- stopwords ------------------------------------- #

def test_signal_words_never_removed(pre: Preprocessor) -> None:
    r = pre.process_text("do not buy this, sell and go short, no upside")
    for tok in ("not", "buy", "sell", "short", "no"):
        assert tok in r.tokens                    # allowlist protects direction/negation


def test_generic_stopwords_removed(pre: Preprocessor) -> None:
    r = pre.process_text("this is the market today and it is fine")
    for tok in ("this", "is", "the", "market", "today"):
        assert tok not in r.tokens


# --------------------------- structural features --------------------------- #

def test_caps_ratio_and_sentiment_not_lowercased(pre: Preprocessor) -> None:
    r = pre.process_text("STRONG BUY SIGNAL")
    assert r.caps_ratio > 0.8
    assert "STRONG" in r.text_sentiment           # sentiment text keeps case
    assert "strong" in r.tokens                   # token stream is lowercased


# --------------------------- dedup ----------------------------------------- #

def test_content_hash_matches_on_identical_text(pre: Preprocessor) -> None:
    a = pre.process_text("Nifty breakout!")
    b = pre.process_text("nifty   BREAKOUT!")     # case/space differences only
    assert a.content_hash == b.content_hash


# --------------------------- dataset contract ------------------------------ #

def _fixture_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "tweet_id": [1, 2, 3],
            "content_clean": ["Nifty up 🚀 #BankNifty", "same tweet copypasta",
                              "same tweet copypasta"],
            "created_at_utc": [datetime(2026, 8, 4, tzinfo=timezone.utc)] * 3,
        }
    )


def test_process_frame_preserves_and_adds_columns(pre: Preprocessor) -> None:
    df = _fixture_frame()
    out = pre.process_frame(df)
    # every original column preserved
    for col in df.columns:
        assert col in out.columns
    # all 11 new columns added
    for col in Preprocessor.NEW_COLUMNS:
        assert col in out.columns
    assert out.height == df.height
    # exact duplicates counted (rows 2 & 3 share content)
    dup = dict(zip(out["tweet_id"].to_list(), out["duplicate_count"].to_list()))
    assert dup[2] == 2 and dup[3] == 2 and dup[1] == 1


def test_public_helper_runs() -> None:
    r = preprocess_text("quick $NIFTY check #intraday 🚀")
    assert r.text_tfidf and r.tokens
