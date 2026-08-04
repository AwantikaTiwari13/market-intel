"""Stage 5 — visualisation for the Market Intelligence Pipeline.

Renders five publication-quality figures from the long-format
``data/aggregated.parquet`` (Stage 4). matplotlib only (no seaborn); every
figure is written to ``plots/`` at 300 dpi.

Figures
-------
1. ``sentiment_distribution.png``  — overall positive / neutral / negative counts.
2. ``hourly_sentiment.png``        — mean weighted sentiment vs IST hour + 95% CI band.
3. ``sentiment_by_hashtag.png``    — horizontal bars per hashtag, sorted by sentiment.
4. ``top_cashtags.png``            — top-20 cashtags by tweet count, coloured by sentiment.
5. ``engagement_vs_sentiment.png`` — scatter of mean engagement weight vs sentiment.

This stage only reads ``aggregated.parquet``; it never modifies earlier outputs.
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, file-only backend
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402

log = logging.getLogger("visualize")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "aggregated.parquet"
DEFAULT_PLOTS_DIR = PROJECT_ROOT / "plots"

POS_COLOR = "#2ca02c"
NEU_COLOR = "#7f7f7f"
NEG_COLOR = "#d62728"
LINE_COLOR = "#1f77b4"
DIM_COLORS = {"ist_hour": "#1f77b4", "collected_query": "#ff7f0e", "cashtag": "#2ca02c"}


@dataclass
class VisualizeConfig:
    """Knobs for a visualisation run. No global state."""

    input_path: Path = DEFAULT_INPUT
    output_dir: Path = DEFAULT_PLOTS_DIR
    dpi: int = 300
    top_cashtags: int = 20
    log_level: str = "INFO"


class Visualizer:
    """Builds the pipeline's figures from the aggregated frame."""

    def __init__(self, cfg: VisualizeConfig):
        self.cfg = cfg

    # -- helpers ---------------------------------------------------------- #

    def _dim(self, df: pl.DataFrame, dimension: str) -> pl.DataFrame:
        return df.filter(pl.col("dimension") == dimension)

    def _save(self, fig: plt.Figure, name: str) -> Path:
        """Save a figure to the plots directory at the configured dpi and close it."""
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.cfg.output_dir / name
        fig.savefig(path, dpi=self.cfg.dpi, bbox_inches="tight")
        plt.close(fig)
        log.info("wrote %s", path)
        return path

    def _overall_counts(self, df: pl.DataFrame) -> tuple[int, int, int]:
        """Total positive/neutral/negative counts from a partitioning dimension.

        ``collected_query`` and ``ist_hour`` each partition the tweets exactly
        once, so summing their per-group label counts gives the corpus totals
        (unlike ``cashtag``, which is exploded).
        """
        for dimension in ("collected_query", "ist_hour"):
            sub = self._dim(df, dimension)
            if sub.height:
                return (int(sub["positive_count"].sum()),
                        int(sub["neutral_count"].sum()),
                        int(sub["negative_count"].sum()))
        return (0, 0, 0)

    @staticmethod
    def _sentiment_norm(values: list[float]) -> Normalize:
        """Colour normaliser centred at 0 when the data straddles zero."""
        vmin, vmax = min(values), max(values)
        if vmin == vmax:
            vmin, vmax = vmin - 1.0, vmax + 1.0
        if vmin < 0.0 < vmax:
            return TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        return Normalize(vmin=vmin, vmax=vmax)

    # -- figures ---------------------------------------------------------- #

    def plot_sentiment_distribution(self, df: pl.DataFrame) -> Path:
        """Bar chart of overall positive / neutral / negative tweet counts."""
        pos, neu, neg = self._overall_counts(df)
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(["Positive", "Neutral", "Negative"], [pos, neu, neg],
                      color=[POS_COLOR, NEU_COLOR, NEG_COLOR])
        for bar, value in zip(bars, (pos, neu, neg)):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}",
                    ha="center", va="bottom", fontsize=10)
        ax.set_title("Overall Sentiment Distribution")
        ax.set_xlabel("Sentiment class")
        ax.set_ylabel("Tweet count")
        ax.margins(y=0.12)
        return self._save(fig, "sentiment_distribution.png")

    def plot_hourly_sentiment(self, df: pl.DataFrame) -> Path | None:
        """Line chart of mean weighted sentiment vs IST hour with a 95% CI band."""
        sub = self._dim(df, "ist_hour")
        if sub.is_empty():
            log.warning("no ist_hour rows; skipping hourly_sentiment")
            return None
        sub = sub.with_columns(pl.col("group").cast(pl.Int64).alias("hour")).sort("hour")
        hours = sub["hour"].to_list()
        mean = sub["mean_weighted_sentiment"].to_list()
        lower = sub["ci_lower"].to_list()
        upper = sub["ci_upper"].to_list()

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(hours, mean, marker="o", color=LINE_COLOR, label="Mean weighted sentiment")
        ax.fill_between(hours, lower, upper, color=LINE_COLOR, alpha=0.2,
                        label="95% bootstrap CI")
        ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_title("Hourly Mean Weighted Sentiment (IST)")
        ax.set_xlabel("Hour of day (IST)")
        ax.set_ylabel("Mean weighted sentiment")
        ax.set_xticks(range(0, 24, 2))
        ax.legend()
        return self._save(fig, "hourly_sentiment.png")

    def plot_sentiment_by_hashtag(self, df: pl.DataFrame) -> Path | None:
        """Horizontal bars of mean weighted sentiment per collected hashtag."""
        sub = self._dim(df, "collected_query")
        if sub.is_empty():
            log.warning("no collected_query rows; skipping sentiment_by_hashtag")
            return None
        sub = sub.sort("mean_weighted_sentiment")
        labels = sub["group"].to_list()
        values = sub["mean_weighted_sentiment"].to_list()
        colors = [POS_COLOR if v >= 0 else NEG_COLOR for v in values]

        fig, ax = plt.subplots(figsize=(9, max(4.0, 0.45 * len(labels))))
        ax.barh(labels, values, color=colors)
        ax.axvline(0.0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_title("Mean Weighted Sentiment by Collected Hashtag")
        ax.set_xlabel("Mean weighted sentiment")
        ax.set_ylabel("Collected hashtag")
        return self._save(fig, "sentiment_by_hashtag.png")

    def plot_top_cashtags(self, df: pl.DataFrame) -> Path | None:
        """Top-N cashtags by tweet count, bars coloured by mean weighted sentiment."""
        sub = self._dim(df, "cashtag")
        if sub.is_empty():
            log.warning("no cashtag rows; skipping top_cashtags")
            return None
        sub = sub.sort("tweet_count", descending=True).head(self.cfg.top_cashtags)
        sub = sub.sort("tweet_count")  # ascending -> largest bar on top in barh
        labels = sub["group"].to_list()
        counts = sub["tweet_count"].to_list()
        sentiment = sub["mean_weighted_sentiment"].to_list()

        norm = self._sentiment_norm(sentiment)
        cmap = plt.get_cmap("RdYlGn")
        colors = [cmap(norm(s)) for s in sentiment]

        fig, ax = plt.subplots(figsize=(9, max(5.0, 0.4 * len(labels))))
        ax.barh(labels, counts, color=colors)
        ax.set_title(f"Top {len(labels)} Cashtags by Tweet Count")
        ax.set_xlabel("Tweet count")
        ax.set_ylabel("Cashtag")

        mappable = ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])
        cbar = fig.colorbar(mappable, ax=ax)
        cbar.set_label("Mean weighted sentiment")
        return self._save(fig, "top_cashtags.png")

    def plot_engagement_vs_sentiment(self, df: pl.DataFrame) -> Path | None:
        """Scatter of mean engagement weight vs mean weighted sentiment per group."""
        if df.is_empty():
            log.warning("empty aggregated frame; skipping engagement_vs_sentiment")
            return None
        fig, ax = plt.subplots(figsize=(8, 6))
        for dimension, color in DIM_COLORS.items():
            sub = self._dim(df, dimension)
            if sub.is_empty():
                continue
            ax.scatter(sub["mean_engagement_weight"].to_list(),
                       sub["mean_weighted_sentiment"].to_list(),
                       s=40, alpha=0.7, color=color, edgecolors="black",
                       linewidths=0.4, label=dimension)
        ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
        ax.set_title("Engagement vs Sentiment (per group)")
        ax.set_xlabel("Mean engagement weight")
        ax.set_ylabel("Mean weighted sentiment")
        ax.legend(title="Group dimension")
        return self._save(fig, "engagement_vs_sentiment.png")

    # -- orchestration ---------------------------------------------------- #

    def run(self) -> list[Path]:
        """Read the aggregated parquet and render every figure."""
        log.info("reading %s", self.cfg.input_path)
        df = pl.read_parquet(self.cfg.input_path)
        log.info("loaded %d groups", df.height)

        figures = [
            self.plot_sentiment_distribution(df),
            self.plot_hourly_sentiment(df),
            self.plot_sentiment_by_hashtag(df),
            self.plot_top_cashtags(df),
            self.plot_engagement_vs_sentiment(df),
        ]
        paths = [p for p in figures if p is not None]
        log.info("rendered %d/%d figures into %s", len(paths), len(figures), self.cfg.output_dir)
        return paths


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def visualize_dataset(input_path: Path = DEFAULT_INPUT,
                      output_dir: Path = DEFAULT_PLOTS_DIR,
                      cfg: VisualizeConfig | None = None) -> list[Path]:
    """Render all figures from an aggregated parquet."""
    cfg = cfg or VisualizeConfig()
    cfg.input_path, cfg.output_dir = Path(input_path), Path(output_dir)
    return Visualizer(cfg).run()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 5 — visualisation.")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--top-cashtags", type=int, default=20)
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )
    cfg = VisualizeConfig(
        input_path=args.input,
        output_dir=args.output_dir,
        dpi=args.dpi,
        top_cashtags=args.top_cashtags,
        log_level=args.log_level,
    )
    if not cfg.input_path.exists():
        log.error("input parquet not found: %s", cfg.input_path)
        return 2
    try:
        Visualizer(cfg).run()
    except Exception:  # noqa: BLE001
        log.exception("visualisation failed")
        return 1
    print(f"figures -> {cfg.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
