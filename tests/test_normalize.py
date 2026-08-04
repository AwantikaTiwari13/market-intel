"""Runs without any X account. Verifies transform, schema roundtrip, unicode, dedup."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pyarrow.parquet as pq

from market_intel.normalize import normalize_text, tweet_to_record
from market_intel.schema import records_to_table


def _fake_user(username="trader_raj", followers=1234):
    return SimpleNamespace(username=username, followersCount=followers)


def _fake_tweet(tid, text, tags, cashtags=(), mentions=()):
    return SimpleNamespace(
        id=tid,
        user=_fake_user(),
        date=datetime(2026, 8, 4, 9, 30, tzinfo=timezone.utc),  # 15:00 IST
        rawContent=text,
        lang="en",
        likeCount=10, retweetCount=2, replyCount=1, quoteCount=0,
        viewCount=500, bookmarkedCount=3,
        hashtags=list(tags), cashtags=list(cashtags),
        mentionedUsers=[SimpleNamespace(username=m) for m in mentions],
        retweetedTweet=None, quotedTweet=None, inReplyToTweetId=None,
    )


def test_unicode_preserved_and_cleaned():
    # Hinglish + Devanagari + emoji + a zero-width SPACE (should be stripped)
    dirty = "BankNifty  \u200bलॉन्ग position 🚀🔥  banao"
    clean = normalize_text(dirty)
    assert "\u200b" not in clean                 # noise invisible removed
    assert "लॉन्ग" in clean                       # Devanagari preserved
    assert "🚀" in clean and "🔥" in clean         # emoji preserved
    assert "  " not in clean                      # whitespace collapsed


def test_record_extraction():
    tw = _fake_tweet(111, "buy $RELIANCE #banknifty", ["banknifty"],
                     cashtags=["RELIANCE"], mentions=["zerodha"])
    r = tweet_to_record(tw, query="#banknifty")
    assert r["tweet_id"] == 111
    assert r["username"] == "trader_raj"
    assert r["ist_hour"] == 15                     # 09:30 UTC -> 15:00 IST
    assert r["hashtags"] == ["banknifty"]
    assert r["cashtags"] == ["RELIANCE"]
    assert r["mentions"] == ["zerodha"]
    assert r["like_count"] == 10 and r["view_count"] == 500
    assert r["is_retweet"] is False


def test_dedup_and_parquet_roundtrip(tmp_path):
    tweets = [
        _fake_tweet(1, "nifty breakout 🚀", ["nifty50"]),
        _fake_tweet(2, "banknifty लॉन्ग", ["banknifty"]),
        _fake_tweet(1, "nifty breakout 🚀", ["nifty50"]),  # duplicate id
    ]
    seen, records = set(), []
    for tw in tweets:
        if tw.id in seen:
            continue
        seen.add(tw.id)
        records.append(tweet_to_record(tw))
    assert len(records) == 2                       # dedup worked

    path = tmp_path / "t.parquet"
    table = records_to_table(records)
    pq.write_table(table, path, compression="zstd")

    back = pq.read_table(path)
    assert back.num_rows == 2
    # Devanagari survives the Parquet roundtrip
    assert any("लॉन्ग" in v for v in back.column("content_clean").to_pylist())
    print("OK: 2 unique rows, unicode intact, schema roundtrip clean")
