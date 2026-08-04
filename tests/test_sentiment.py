"""Tests for Stage 3 finance-aware sentiment (offline)."""
from __future__ import annotations

import polars as pl
import pytest

from market_intel.sentiment import (
    NEW_COLUMNS,
    FinanceSentimentAnalyzer,
    SentimentConfig,
    analyze_dataset,
)


@pytest.fixture(scope="module")
def an() -> FinanceSentimentAnalyzer:
    return FinanceSentimentAnalyzer(SentimentConfig())


# --------------------------- component overlays ---------------------------- #

def test_finance_overlay_directional(an: FinanceSentimentAnalyzer) -> None:
    assert an.finance_score(["breakout", "rally"]) > 0.5
    assert an.finance_score(["crash", "dump"]) < -0.5
    assert an.finance_score(["nifty", "expiry"]) == pytest.approx(0.0)  # neutral tokens


def test_devanagari_finance_terms_scored(an: FinanceSentimentAnalyzer) -> None:
    assert an.finance_score(["तेजी"]) > 0.0      # bullish (Hindi)
    assert an.finance_score(["मंदी"]) < 0.0      # bearish (Hindi)


def test_emoji_overlay(an: FinanceSentimentAnalyzer) -> None:
    assert an.emoji_score(["🚀", "📈"]) > 0.5
    assert an.emoji_score(["📉", "🐻"]) < -0.5
    assert an.emoji_score(["🤷"]) == pytest.approx(0.0)  # unknown emoji


# --------------------------- neutralisation -------------------------------- #

def test_technical_terms_neutralised(an: FinanceSentimentAnalyzer) -> None:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    raw = SentimentIntensityAnalyzer()
    # default VADER scores 'support' positively (a finance false signal)...
    assert raw.polarity_scores("support level")["compound"] > 0.0
    # ...our neutralised analyzer scores it flat.
    assert an._vader.lexicon["support"] == 0.0
    assert an._vader.polarity_scores("support level")["compound"] == pytest.approx(0.0)


# --------------------------- blended score --------------------------------- #

def test_bullish_tweet_positive(an: FinanceSentimentAnalyzer) -> None:
    r = an.analyze("nifty breakout above 24000 🚀", ["nifty", "breakout"], ["🚀"])
    assert r.sentiment_score > 0.2
    assert r.sentiment_label == "positive"


def test_bearish_tweet_negative(an: FinanceSentimentAnalyzer) -> None:
    r = an.analyze("market crash incoming 📉 sell", ["crash", "sell"], ["📉"])
    assert r.sentiment_score < -0.2
    assert r.sentiment_label == "negative"


def test_score_stays_in_range(an: FinanceSentimentAnalyzer) -> None:
    r = an.analyze("moon rocket rally surge 🚀🚀🚀", ["moon", "rocket", "rally", "surge"],
                   ["🚀", "🚀", "🚀"])
    assert -1.0 <= r.sentiment_score <= 1.0


# --------------------------- engagement ------------------------------------ #

def test_engagement_weight_monotonic(an: FinanceSentimentAnalyzer) -> None:
    low = an.engagement_weight(0, 0, 0, 0, 0)
    high = an.engagement_weight(500, 100, 50, 20, 20000)
    assert low == pytest.approx(1.0)     # baseline for zero engagement
    assert high > low


def test_weighted_sentiment_is_product(an: FinanceSentimentAnalyzer) -> None:
    r = an.analyze("nifty breakout 🚀", ["breakout"], ["🚀"],
                   likes=100, retweets=10, replies=5, quotes=2, views=1000)
    assert r.weighted_sentiment == pytest.approx(
        round(r.sentiment_score * r.engagement_weight, 4)
    )


# --------------------------- dataset contract ------------------------------ #

def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "tweet_id": [1, 2, 3],
            "text_sentiment": ["nifty breakout 🚀", "crash coming 📉", "expiry today"],
            "tokens": [["nifty", "breakout"], ["crash"], ["expiry"]],
            "emoji_list": [["🚀"], ["📉"], []],
            "like_count": [100, 5, 0],
            "retweet_count": [20, 1, 0],
            "reply_count": [3, 0, 0],
            "quote_count": [1, 0, 0],
            "view_count": [5000, 200, None],  # null views handled
        }
    )


def test_process_frame_columns_and_preservation(an: FinanceSentimentAnalyzer) -> None:
    df = _frame()
    out = an.process_frame(df)
    for col in df.columns:
        assert col in out.columns
    for col in NEW_COLUMNS:
        assert col in out.columns
    assert out.height == df.height
    labels = out["sentiment_label"].to_list()
    assert labels[0] == "positive" and labels[1] == "negative"


def test_missing_text_column_raises() -> None:
    an = FinanceSentimentAnalyzer(SentimentConfig(text_column="nope"))
    with pytest.raises(KeyError):
        an.process_frame(_frame())


def test_end_to_end_writes_output(tmp_path) -> None:
    src = tmp_path / "features.parquet"
    _frame().write_parquet(src)
    out = tmp_path / "sentiment.parquet"
    analyze_dataset(src, out)
    assert out.exists()
    back = pl.read_parquet(out)
    assert back.height == 3
    assert set(NEW_COLUMNS).issubset(back.columns)
