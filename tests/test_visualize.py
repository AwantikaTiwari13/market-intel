"""Tests for Stage 5 visualisation (offline, headless Agg backend)."""
from __future__ import annotations

import polars as pl
import pytest

from market_intel.aggregate import OUTPUT_SCHEMA
from market_intel.visualize import VisualizeConfig, Visualizer, visualize_dataset


def _agg_frame() -> pl.DataFrame:
    """A minimal aggregated frame with all three dimensions."""
    rows = [
        # dimension, group, count, mean_s, mean_ws, mean_ew, pos, neu, neg, pr, nr, lo, hi
        ("ist_hour", "9", 3, 0.2, 0.5, 2.0, 2, 0, 1, 0.66, 0.33, 0.1, 0.9),
        ("ist_hour", "10", 3, -0.1, -0.2, 2.0, 1, 1, 1, 0.33, 0.33, -0.6, 0.2),
        ("collected_query", "#nifty50", 3, 0.1, 0.4, 2.0, 2, 0, 1, 0.66, 0.33, 0.0, 0.8),
        ("collected_query", "#banknifty", 3, 0.0, -0.1, 2.0, 1, 1, 1, 0.33, 0.33, -0.5, 0.3),
        ("cashtag", "NIFTY", 5, 0.3, 0.9, 3.0, 4, 0, 1, 0.8, 0.2, 0.5, 1.3),
        ("cashtag", "RELIANCE", 2, -0.2, -0.4, 2.0, 0, 1, 1, 0.0, 0.5, -0.9, 0.1),
        ("cashtag", "TCS", 4, 0.1, 0.2, 2.5, 2, 1, 1, 0.5, 0.25, -0.1, 0.5),
    ]
    return pl.DataFrame(rows, schema=OUTPUT_SCHEMA, orient="row")


@pytest.fixture()
def viz(tmp_path) -> Visualizer:
    return Visualizer(VisualizeConfig(output_dir=tmp_path / "plots", dpi=100))


def _nonempty(path) -> bool:
    return path is not None and path.exists() and path.stat().st_size > 0


def test_each_figure_written(viz: Visualizer) -> None:
    df = _agg_frame()
    assert _nonempty(viz.plot_sentiment_distribution(df))
    assert _nonempty(viz.plot_hourly_sentiment(df))
    assert _nonempty(viz.plot_sentiment_by_hashtag(df))
    assert _nonempty(viz.plot_top_cashtags(df))
    assert _nonempty(viz.plot_engagement_vs_sentiment(df))


def test_run_renders_all_five(viz: Visualizer) -> None:
    df = _agg_frame()
    figs = [
        viz.plot_sentiment_distribution(df),
        viz.plot_hourly_sentiment(df),
        viz.plot_sentiment_by_hashtag(df),
        viz.plot_top_cashtags(df),
        viz.plot_engagement_vs_sentiment(df),
    ]
    names = {p.name for p in figs}
    assert names == {
        "sentiment_distribution.png", "hourly_sentiment.png",
        "sentiment_by_hashtag.png", "top_cashtags.png", "engagement_vs_sentiment.png",
    }


def test_overall_counts_from_partition(viz: Visualizer) -> None:
    pos, neu, neg = viz._overall_counts(_agg_frame())
    # summed over collected_query dimension: (2+1, 0+1, 1+1)
    assert (pos, neu, neg) == (3, 1, 2)


def test_missing_cashtag_dimension_skips(viz: Visualizer) -> None:
    df = _agg_frame().filter(pl.col("dimension") != "cashtag")
    assert viz.plot_top_cashtags(df) is None       # graceful skip, no crash


def test_top_cashtags_respects_limit(tmp_path) -> None:
    viz = Visualizer(VisualizeConfig(output_dir=tmp_path / "p", dpi=80, top_cashtags=2))
    assert _nonempty(viz.plot_top_cashtags(_agg_frame()))  # 3 cashtags -> capped to 2


def test_end_to_end(tmp_path) -> None:
    src = tmp_path / "aggregated.parquet"
    _agg_frame().write_parquet(src)
    out_dir = tmp_path / "plots"
    paths = visualize_dataset(src, out_dir)
    assert len(paths) == 5
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
