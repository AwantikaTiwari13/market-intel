"""Stage 4 — aggregation & statistical analysis for the Market Intelligence Pipeline.

Rolls the per-tweet Stage 3 scores up to group level along three dimensions:

* ``ist_hour``        — intraday sentiment rhythm,
* ``collected_query`` — per-hashtag sentiment,
* ``cashtag``         — per-instrument sentiment (multi-cashtag tweets are
  exploded so each ticker gets the tweet, and symbols are upper-cased so
  ``$NIFTY`` / ``$nifty`` do not fragment).

For every group it reports counts, label breakdown, mean sentiment / weighted
sentiment / engagement weight, and a 95 % bootstrap confidence interval for the
mean weighted sentiment. Each group is bootstrapped with a seed derived from a
fixed base seed plus the group key, so results are reproducible and independent
of iteration order.

Output is a single long-format ``data/aggregated.parquet`` with a ``dimension``
discriminator, giving all three groupings one uniform schema. No visualisation,
dashboards, or reports — those are later stages.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

log = logging.getLogger("aggregate")

# --------------------------------------------------------------------------- #
# Paths / schema
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "sentiment.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "aggregated.parquet"

OUTPUT_SCHEMA: dict[str, pl.DataType] = {
    "dimension": pl.Utf8,
    "group": pl.Utf8,
    "tweet_count": pl.Int64,
    "mean_sentiment": pl.Float64,
    "mean_weighted_sentiment": pl.Float64,
    "mean_engagement_weight": pl.Float64,
    "positive_count": pl.Int64,
    "neutral_count": pl.Int64,
    "negative_count": pl.Int64,
    "positive_ratio": pl.Float64,
    "negative_ratio": pl.Float64,
    "ci_lower": pl.Float64,
    "ci_upper": pl.Float64,
}
COLUMN_ORDER: list[str] = list(OUTPUT_SCHEMA)


@dataclass
class AggregateConfig:
    """Knobs for an aggregation run. No global state."""

    input_path: Path = DEFAULT_INPUT
    output_path: Path = DEFAULT_OUTPUT
    # source columns
    hour_col: str = "ist_hour"
    query_col: str = "collected_query"
    cashtag_col: str = "cashtags"
    sentiment_col: str = "sentiment_score"
    weighted_col: str = "weighted_sentiment"
    engagement_col: str = "engagement_weight"
    label_col: str = "sentiment_label"
    # bootstrap
    bootstrap_iterations: int = 1000
    ci_level: float = 0.95
    seed: int = 42
    log_level: str = "INFO"


def _stable_seed(key: str) -> int:
    """Deterministic 32-bit seed from a group key (order-independent bootstrap)."""
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16)


# --------------------------------------------------------------------------- #
# Aggregator
# --------------------------------------------------------------------------- #

class Aggregator:
    """Groups Stage 3 sentiment and attaches bootstrap CIs."""

    def __init__(self, cfg: AggregateConfig):
        self.cfg = cfg

    # -- bootstrap -------------------------------------------------------- #

    def bootstrap_ci(self, values: np.ndarray, group_key: str) -> tuple[float, float]:
        """95 % (or ``ci_level``) bootstrap CI for the mean of ``values``.

        Reproducible: the RNG is seeded from the base seed plus a hash of the
        group key, so the interval is independent of group iteration order.
        Groups with fewer than two observations (or 0 iterations) collapse the
        CI to the point mean.
        """
        n = int(values.size)
        if n == 0:
            return 0.0, 0.0
        mean = float(values.mean())
        if n < 2 or self.cfg.bootstrap_iterations <= 0:
            return round(mean, 6), round(mean, 6)

        rng = np.random.default_rng([self.cfg.seed, _stable_seed(group_key)])
        idx = rng.integers(0, n, size=(self.cfg.bootstrap_iterations, n))
        boot_means = values[idx].mean(axis=1)
        tail = (1.0 - self.cfg.ci_level) / 2.0 * 100.0
        lo, hi = np.percentile(boot_means, [tail, 100.0 - tail])
        return round(float(lo), 6), round(float(hi), 6)

    # -- per-dimension aggregation ---------------------------------------- #

    def _aggregate(self, long: pl.DataFrame, dimension: str) -> pl.DataFrame:
        """Aggregate a long frame (columns: group + the score columns)."""
        if long.height == 0:
            log.warning("dimension '%s' produced no groups", dimension)
            return pl.DataFrame(schema=OUTPUT_SCHEMA)

        c = self.cfg
        agg = (
            long.group_by("group")
            .agg([
                pl.len().cast(pl.Int64).alias("tweet_count"),
                pl.col(c.sentiment_col).mean().round(6).alias("mean_sentiment"),
                pl.col(c.weighted_col).mean().round(6).alias("mean_weighted_sentiment"),
                pl.col(c.engagement_col).mean().round(6).alias("mean_engagement_weight"),
                (pl.col(c.label_col) == "positive").sum().cast(pl.Int64).alias("positive_count"),
                (pl.col(c.label_col) == "neutral").sum().cast(pl.Int64).alias("neutral_count"),
                (pl.col(c.label_col) == "negative").sum().cast(pl.Int64).alias("negative_count"),
                pl.col(c.weighted_col).alias("_ws_values"),  # list, for bootstrap
            ])
            .with_columns([
                (pl.col("positive_count") / pl.col("tweet_count")).round(6).alias("positive_ratio"),
                (pl.col("negative_count") / pl.col("tweet_count")).round(6).alias("negative_ratio"),
                pl.col("group").cast(pl.Utf8),
            ])
        )

        lowers: list[float] = []
        uppers: list[float] = []
        for row in agg.iter_rows(named=True):
            values = np.asarray(row["_ws_values"], dtype=float)
            lo, hi = self.bootstrap_ci(values, f"{dimension}:{row['group']}")
            lowers.append(lo)
            uppers.append(hi)

        agg = (
            agg.drop("_ws_values")
            .with_columns([
                pl.lit(dimension).alias("dimension"),
                pl.Series("ci_lower", lowers, dtype=pl.Float64),
                pl.Series("ci_upper", uppers, dtype=pl.Float64),
            ])
            .select(COLUMN_ORDER)
        )
        log.info("dimension '%s': %d groups", dimension, agg.height)
        return agg

    # -- long-frame builders ---------------------------------------------- #

    def _score_columns(self) -> list[str]:
        c = self.cfg
        return [c.sentiment_col, c.weighted_col, c.engagement_col, c.label_col]

    def _by_scalar(self, df: pl.DataFrame, key_col: str) -> pl.DataFrame:
        """Long frame keyed on a scalar column (ist_hour or collected_query)."""
        return (
            df.select([pl.col(key_col).alias("group"), *self._score_columns()])
            .drop_nulls("group")
        )

    def _by_cashtag(self, df: pl.DataFrame) -> pl.DataFrame:
        """Long frame keyed on exploded, upper-cased cashtags."""
        base = df.select([pl.col(self.cfg.cashtag_col).alias("group"), *self._score_columns()])
        base = base.filter(pl.col("group").list.len() > 0)  # no empty lists reach explode
        with warnings.catch_warnings():
            # empties already filtered, so the Polars-2.0 empty_as_null default is moot
            warnings.simplefilter("ignore", DeprecationWarning)
            exploded = base.explode("group")
        return (
            exploded.drop_nulls("group")
            .filter(pl.col("group") != "")
            .with_columns(pl.col("group").str.to_uppercase())
        )

    # -- orchestration ---------------------------------------------------- #

    def run_frame(self, df: pl.DataFrame) -> pl.DataFrame:
        """Aggregate all three dimensions and concatenate to long format."""
        required = [self.cfg.sentiment_col, self.cfg.weighted_col,
                    self.cfg.engagement_col, self.cfg.label_col]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise KeyError(f"required columns missing from input: {missing}")

        parts: list[pl.DataFrame] = []
        if self.cfg.hour_col in df.columns:
            parts.append(self._aggregate(self._by_scalar(df, self.cfg.hour_col), "ist_hour"))
        if self.cfg.query_col in df.columns:
            parts.append(self._aggregate(self._by_scalar(df, self.cfg.query_col), "collected_query"))
        if self.cfg.cashtag_col in df.columns:
            parts.append(self._aggregate(self._by_cashtag(df), "cashtag"))

        result = pl.concat(parts, how="vertical") if parts else pl.DataFrame(schema=OUTPUT_SCHEMA)
        return result.sort(["dimension", "group"])

    def run(self) -> pl.DataFrame:
        """Read input parquet, aggregate, write output parquet, return the frame."""
        log.info("reading %s", self.cfg.input_path)
        df = pl.read_parquet(self.cfg.input_path)
        log.info("loaded %d rows", df.height)

        out = self.run_frame(df)

        self.cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
        out.write_parquet(self.cfg.output_path, compression="zstd")
        log.info("wrote %s (%d groups across %d dimensions)",
                 self.cfg.output_path, out.height, out["dimension"].n_unique())
        return out


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def aggregate_dataset(input_path: Path = DEFAULT_INPUT,
                      output_path: Path = DEFAULT_OUTPUT,
                      cfg: AggregateConfig | None = None) -> pl.DataFrame:
    """Run Stage 4 end-to-end and write the output."""
    cfg = cfg or AggregateConfig()
    cfg.input_path, cfg.output_path = Path(input_path), Path(output_path)
    return Aggregator(cfg).run()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 4 — aggregation & bootstrap CIs.")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--bootstrap-iterations", type=int, default=1000)
    p.add_argument("--ci-level", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )
    cfg = AggregateConfig(
        input_path=args.input,
        output_path=args.output,
        bootstrap_iterations=args.bootstrap_iterations,
        ci_level=args.ci_level,
        seed=args.seed,
        log_level=args.log_level,
    )
    if not cfg.input_path.exists():
        log.error("input parquet not found: %s", cfg.input_path)
        return 2
    try:
        Aggregator(cfg).run()
    except Exception:  # noqa: BLE001
        log.exception("aggregation failed")
        return 1
    print(f"aggregated -> {cfg.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
