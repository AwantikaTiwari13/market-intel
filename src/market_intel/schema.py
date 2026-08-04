"""Explicit Parquet/Arrow schema.

An explicit schema (vs. inferring per batch) keeps column types stable across
incremental row-group writes and makes the store predictable for the downstream
Polars/DuckDB query path.
"""
from __future__ import annotations

import pyarrow as pa

TWEET_SCHEMA = pa.schema(
    [
        ("tweet_id", pa.int64()),
        ("username", pa.string()),
        ("user_followers", pa.int64()),
        ("created_at_utc", pa.timestamp("us", tz="UTC")),
        ("ist_hour", pa.int8()),
        ("content_raw", pa.string()),
        ("content_clean", pa.string()),
        ("lang", pa.string()),
        ("like_count", pa.int64()),
        ("retweet_count", pa.int64()),
        ("reply_count", pa.int64()),
        ("quote_count", pa.int64()),
        ("view_count", pa.int64()),
        ("bookmark_count", pa.int64()),
        ("hashtags", pa.list_(pa.string())),
        ("cashtags", pa.list_(pa.string())),
        ("mentions", pa.list_(pa.string())),
        ("is_retweet", pa.bool_()),
        ("is_quote", pa.bool_()),
        ("reply_to_tweet_id", pa.int64()),
        ("collected_query", pa.string()),
    ]
)


def records_to_table(records: list[dict], schema: pa.Schema = TWEET_SCHEMA) -> pa.Table:
    """Coerce a list of dicts to the fixed schema (fills missing keys with null)."""
    cols = {name: [r.get(name) for r in records] for name in schema.names}
    return pa.table(cols, schema=schema)
