"""Stage 3 — finance-aware sentiment analysis for the Market Intelligence Pipeline.

VADER is the base engine, run on the Stage 1 ``text_sentiment`` column (faithful
casing / negation / raw emoji). It is made finance-aware three ways:

1. **Neutralisation** — finance-technical terms VADER mis-scores (e.g. it scores
   "support" positively) are zeroed in its lexicon so they stop leaking sentiment.
2. **Finance overlay** (``finance_score``) — a small bullish/bearish lexicon
   (English + romanised Hinglish + Devanagari) scored over the ``tokens`` column.
3. **Emoji overlay** (``emoji_score``) — a FinTwit emoji lexicon scored over the
   ``emoji_list`` column (VADER gives 🚀 a flat 0).

``sentiment_score`` blends the neutralised VADER base with the two overlays (no
double counting: finance terms and finance emoji are *not* in VADER's lexicon).
``engagement_weight`` log-compresses likes / reposts / replies / quotes / views,
and ``weighted_sentiment = sentiment_score × engagement_weight``.

Reads ``data/features.parquet``; writes ``data/sentiment.parquet`` with every
existing column preserved and the six new columns appended. No aggregation, no
visualisation, no spam/confidence columns (those are later stages).
"""
from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

log = logging.getLogger("sentiment")

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "features.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "sentiment.parquet"

NEW_COLUMNS: tuple[str, ...] = (
    "sentiment_score", "sentiment_label", "finance_score",
    "emoji_score", "engagement_weight", "weighted_sentiment",
)

# --------------------------------------------------------------------------- #
# Finance-aware lexicons (embedded, deliberately small)
# --------------------------------------------------------------------------- #

# Token -> polarity in [-1, 1]. Keys are lowercase to match the Stage 1 token
# stream (English + romanised Hinglish + Devanagari market vocabulary).
FINANCE_LEXICON: dict[str, float] = {
    # bullish
    "buy": 0.6, "buying": 0.6, "long": 0.5, "bull": 0.7, "bullish": 0.9,
    "breakout": 0.8, "rally": 0.9, "surge": 0.9, "upside": 0.7, "uptrend": 0.8,
    "gain": 0.7, "gains": 0.7, "profit": 0.7, "moon": 0.9, "rocket": 0.9,
    "multibagger": 0.9, "accumulate": 0.5, "strong": 0.5, "beat": 0.5,
    "outperform": 0.7, "green": 0.5, "momentum": 0.4, "recover": 0.5,
    # bearish
    "sell": -0.3, "selloff": -0.8, "short": -0.5, "bear": -0.7, "bearish": -0.9,
    "breakdown": -0.8, "crash": -0.95, "dump": -0.8, "fall": -0.6, "falling": -0.6,
    "loss": -0.7, "losses": -0.7, "downtrend": -0.8, "plunge": -0.9, "tank": -0.8,
    "panic": -0.8, "weak": -0.5, "correction": -0.4, "red": -0.5, "slump": -0.8,
    # romanised Hinglish
    "tezi": 0.8, "teji": 0.8, "mandi": -0.8, "lele": 0.4, "bech": -0.3,
    # Devanagari
    "तेजी": 0.8, "मंदी": -0.8, "मजबूत": 0.5, "गिरावट": -0.7, "लॉन्ग": 0.4,
    # finance-technical -> explicitly neutral (level talk, not sentiment)
    "support": 0.0, "resistance": 0.0, "target": 0.0, "call": 0.0, "put": 0.0,
    "expiry": 0.0, "cmp": 0.0, "oi": 0.0, "pcr": 0.0, "vwap": 0.0, "sl": -0.2,
}

# Finance-technical terms to zero out inside VADER's own lexicon (it mis-scores
# these), so the neutralised base doesn't leak sentiment for level talk.
VADER_NEUTRALISE: tuple[str, ...] = ("support", "resistance", "call", "put", "target")

# Emoji -> polarity in [-1, 1] (FinTwit conventions; VADER underweights these).
EMOJI_LEXICON: dict[str, float] = {
    "🚀": 0.9, "📈": 0.7, "🐂": 0.7, "💰": 0.6, "💹": 0.7, "🟢": 0.5, "✅": 0.4,
    "🔥": 0.5, "💎": 0.6, "🙌": 0.4, "🤑": 0.6, "👍": 0.4, "🎯": 0.3, "💪": 0.4,
    "📉": -0.7, "🐻": -0.7, "🔴": -0.5, "🩸": -0.6, "💀": -0.6, "⚠️": -0.3,
    "😭": -0.5, "📛": -0.4, "👎": -0.4, "😱": -0.5, "🚨": -0.3, "❌": -0.4,
}


# --------------------------------------------------------------------------- #
# Configuration / result
# --------------------------------------------------------------------------- #

@dataclass
class SentimentConfig:
    """Knobs for a sentiment run. No global state."""

    input_path: Path = DEFAULT_INPUT
    output_path: Path = DEFAULT_OUTPUT
    text_column: str = "text_sentiment"
    tokens_column: str = "tokens"
    emoji_column: str = "emoji_list"
    # engagement source columns
    like_col: str = "like_count"
    retweet_col: str = "retweet_count"
    reply_col: str = "reply_count"
    quote_col: str = "quote_count"
    view_col: str = "view_count"
    # blend weights for sentiment_score
    finance_weight: float = 0.5
    emoji_weight: float = 0.3
    # label thresholds (VADER convention)
    pos_threshold: float = 0.05
    neg_threshold: float = -0.05
    # engagement component weights
    engagement_weights: dict[str, float] = field(default_factory=lambda: {
        "like": 1.0, "retweet": 1.0, "reply": 0.7, "quote": 0.8, "view": 0.3,
    })
    log_level: str = "INFO"


@dataclass
class SentimentResult:
    """Per-tweet sentiment output (the unit-test seam)."""

    sentiment_score: float
    sentiment_label: str
    finance_score: float
    emoji_score: float
    engagement_weight: float
    weighted_sentiment: float


def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# --------------------------------------------------------------------------- #
# Analyzer
# --------------------------------------------------------------------------- #

class FinanceSentimentAnalyzer:
    """VADER extended with finance + emoji awareness and engagement weighting."""

    def __init__(self, cfg: SentimentConfig):
        self.cfg = cfg
        self._vader = SentimentIntensityAnalyzer()
        # Neutralise finance-technical terms VADER mis-scores.
        for term in VADER_NEUTRALISE:
            self._vader.lexicon[term] = 0.0

    # -- component scores ------------------------------------------------- #

    def finance_score(self, tokens: list[str]) -> float:
        """Bullish/bearish polarity from the finance lexicon, squashed to [-1, 1]."""
        total = sum(FINANCE_LEXICON[t] for t in tokens if t in FINANCE_LEXICON)
        return round(math.tanh(total), 4)

    def emoji_score(self, emojis: list[str]) -> float:
        """FinTwit emoji polarity, squashed to [-1, 1]."""
        total = sum(EMOJI_LEXICON[e] for e in emojis if e in EMOJI_LEXICON)
        return round(math.tanh(total), 4)

    def engagement_weight(self, likes: int, retweets: int, replies: int,
                          quotes: int, views: int) -> float:
        """Log-compressed, weighted engagement -> multiplier in [1, ~).

        log1p compresses the huge dynamic range (views >> likes); a zero-
        engagement tweet gets the baseline weight 1.0.
        """
        w = self.cfg.engagement_weights
        raw = (
            w["like"] * math.log1p(max(likes, 0))
            + w["retweet"] * math.log1p(max(retweets, 0))
            + w["reply"] * math.log1p(max(replies, 0))
            + w["quote"] * math.log1p(max(quotes, 0))
            + w["view"] * math.log1p(max(views, 0))
        )
        return round(1.0 + raw, 4)

    def label(self, score: float) -> str:
        if score >= self.cfg.pos_threshold:
            return "positive"
        if score <= self.cfg.neg_threshold:
            return "negative"
        return "neutral"

    # -- full per-tweet scoring ------------------------------------------- #

    def analyze(self, text: str, tokens: list[str], emojis: list[str],
                likes: int = 0, retweets: int = 0, replies: int = 0,
                quotes: int = 0, views: int = 0) -> SentimentResult:
        """Score one tweet and return all six sentiment fields."""
        base = self._vader.polarity_scores(text or "")["compound"]
        fin = self.finance_score(tokens or [])
        emo = self.emoji_score(emojis or [])

        score = round(_clamp(base + self.cfg.finance_weight * fin
                             + self.cfg.emoji_weight * emo), 4)
        weight = self.engagement_weight(likes, retweets, replies, quotes, views)
        return SentimentResult(
            sentiment_score=score,
            sentiment_label=self.label(score),
            finance_score=fin,
            emoji_score=emo,
            engagement_weight=weight,
            weighted_sentiment=round(score * weight, 4),
        )

    # -- dataset pass ----------------------------------------------------- #

    def process_frame(self, df: pl.DataFrame) -> pl.DataFrame:
        """Append the six sentiment columns, preserving all existing columns."""
        if self.cfg.text_column not in df.columns:
            raise KeyError(f"text column '{self.cfg.text_column}' not in dataset")
        collisions = [c for c in NEW_COLUMNS if c in df.columns]
        if collisions:
            raise ValueError(f"sentiment columns already present: {collisions}")

        def col_str(name: str) -> list:
            return df[name].to_list() if name in df.columns else [None] * df.height

        def col_int(name: str) -> list[int]:
            if name not in df.columns:
                return [0] * df.height
            return df[name].fill_null(0).cast(pl.Int64).to_list()

        texts = col_str(self.cfg.text_column)
        tokens = col_str(self.cfg.tokens_column)
        emojis = col_str(self.cfg.emoji_column)
        likes = col_int(self.cfg.like_col)
        retweets = col_int(self.cfg.retweet_col)
        replies = col_int(self.cfg.reply_col)
        quotes = col_int(self.cfg.quote_col)
        views = col_int(self.cfg.view_col)

        results = [
            self.analyze(texts[i], tokens[i] or [], emojis[i] or [],
                         likes[i], retweets[i], replies[i], quotes[i], views[i])
            for i in range(df.height)
        ]

        return df.with_columns([
            pl.Series("sentiment_score", [r.sentiment_score for r in results], dtype=pl.Float64),
            pl.Series("sentiment_label", [r.sentiment_label for r in results], dtype=pl.Utf8),
            pl.Series("finance_score", [r.finance_score for r in results], dtype=pl.Float64),
            pl.Series("emoji_score", [r.emoji_score for r in results], dtype=pl.Float64),
            pl.Series("engagement_weight", [r.engagement_weight for r in results], dtype=pl.Float64),
            pl.Series("weighted_sentiment", [r.weighted_sentiment for r in results], dtype=pl.Float64),
        ])

    def run(self) -> pl.DataFrame:
        """Read input parquet, score, write output parquet, return the frame."""
        log.info("reading %s", self.cfg.input_path)
        df = pl.read_parquet(self.cfg.input_path)
        log.info("loaded %d rows", df.height)

        out = self.process_frame(df)

        dist = out.group_by("sentiment_label").len().sort("len", descending=True)
        log.info("label distribution: %s",
                 dict(zip(dist["sentiment_label"], dist["len"])))

        self.cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
        out.write_parquet(self.cfg.output_path, compression="zstd")
        log.info("wrote %s (%d columns)", self.cfg.output_path, len(out.columns))
        return out


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def analyze_text(text: str, tokens: list[str] | None = None,
                 emojis: list[str] | None = None,
                 cfg: SentimentConfig | None = None) -> SentimentResult:
    """Score a single tweet (convenience wrapper)."""
    analyzer = FinanceSentimentAnalyzer(cfg or SentimentConfig())
    return analyzer.analyze(text, tokens or [], emojis or [])


def analyze_dataset(input_path: Path = DEFAULT_INPUT,
                    output_path: Path = DEFAULT_OUTPUT,
                    cfg: SentimentConfig | None = None) -> pl.DataFrame:
    """Run Stage 3 end-to-end and write the output."""
    cfg = cfg or SentimentConfig()
    cfg.input_path, cfg.output_path = Path(input_path), Path(output_path)
    return FinanceSentimentAnalyzer(cfg).run()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3 — finance-aware sentiment.")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--text-column", default="text_sentiment")
    p.add_argument("--finance-weight", type=float, default=0.5)
    p.add_argument("--emoji-weight", type=float, default=0.3)
    p.add_argument("--pos-threshold", type=float, default=0.05)
    p.add_argument("--neg-threshold", type=float, default=-0.05)
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )
    cfg = SentimentConfig(
        input_path=args.input,
        output_path=args.output,
        text_column=args.text_column,
        finance_weight=args.finance_weight,
        emoji_weight=args.emoji_weight,
        pos_threshold=args.pos_threshold,
        neg_threshold=args.neg_threshold,
        log_level=args.log_level,
    )
    if not cfg.input_path.exists():
        log.error("input parquet not found: %s", cfg.input_path)
        return 2
    try:
        FinanceSentimentAnalyzer(cfg).run()
    except Exception:  # noqa: BLE001
        log.exception("sentiment analysis failed")
        return 1
    print(f"sentiment -> {cfg.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
