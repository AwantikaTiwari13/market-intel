"""Tweet -> normalized record.

Deliberately has NO twscrape import so it can be unit-tested with synthetic
objects and never touches the network. `collector.py` feeds it real
twscrape.Tweet objects; the test feeds it SimpleNamespace look-alikes.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

# Strip ONLY linguistically-meaningless invisibles. We intentionally KEEP
# U+200C (ZWNJ) and U+200D (ZWJ): both are meaningful in Devanagari conjunct
# formation and in emoji ZWJ sequences. Blindly stripping them corrupts Hindi
# text and breaks compound emoji -- a common bug in "clean everything" pipelines.
_NOISE_INVISIBLES = re.compile(r"[\u200b\u2060\ufeff]")
_WS = re.compile(r"\s+")


def normalize_text(text: str | None) -> str:
    """NFC-normalize, drop noise invisibles, collapse whitespace.

    Preserves emoji, Devanagari, and other non-ASCII content. Never ASCII-folds.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _NOISE_INVISIBLES.sub("", text)
    text = _WS.sub(" ", text).strip()
    return text


def _get(obj, *names, default=None):
    """First non-None attribute among `names`. Tolerates library field renames."""
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            return v
    return default


def _int_or_none(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _str_list(values) -> list[str]:
    out: list[str] = []
    for v in values or []:
        if isinstance(v, str):
            out.append(v.lstrip("#$@").strip())
        else:  # e.g. mentionedUsers -> User objects
            u = _get(v, "username", "screen_name", "displayname")
            if u:
                out.append(str(u).lstrip("@"))
    return [x for x in out if x]


def tweet_to_record(tweet, query: str = "") -> dict:
    """Map a twscrape.Tweet (or look-alike) to a flat, schema-shaped dict."""
    user = _get(tweet, "user")
    date: datetime | None = _get(tweet, "date")

    ist_hour = None
    created_utc = None
    if isinstance(date, datetime):
        created_utc = date
        ist_hour = date.astimezone(IST).hour

    raw = _get(tweet, "rawContent", "content", default="") or ""

    return {
        "tweet_id": _int_or_none(_get(tweet, "id", "id_str")),
        "username": _get(user, "username", "screen_name", default=""),
        "user_followers": _int_or_none(_get(user, "followersCount", "followers_count")),
        "created_at_utc": created_utc,
        "ist_hour": ist_hour,
        "content_raw": raw,
        "content_clean": normalize_text(raw),
        "lang": _get(tweet, "lang", default=""),
        "like_count": _int_or_none(_get(tweet, "likeCount", "favorite_count")),
        "retweet_count": _int_or_none(_get(tweet, "retweetCount")),
        "reply_count": _int_or_none(_get(tweet, "replyCount")),
        "quote_count": _int_or_none(_get(tweet, "quoteCount")),
        "view_count": _int_or_none(_get(tweet, "viewCount")),
        "bookmark_count": _int_or_none(_get(tweet, "bookmarkedCount", "bookmarkCount")),
        "hashtags": _str_list(_get(tweet, "hashtags", default=[])),
        "cashtags": _str_list(_get(tweet, "cashtags", default=[])),
        "mentions": _str_list(_get(tweet, "mentionedUsers", "mentions", default=[])),
        "is_retweet": _get(tweet, "retweetedTweet") is not None,
        "is_quote": _get(tweet, "quotedTweet") is not None,
        "reply_to_tweet_id": _int_or_none(_get(tweet, "inReplyToTweetId")),
        "collected_query": query,
    }
