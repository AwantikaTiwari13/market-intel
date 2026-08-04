from __future__ import annotations

from dataclasses import dataclass, field


# NOTE: no `lang:` filter on purpose. Indian FinTwit is Hinglish + Hindi +
# English; filtering by language would silently drop most Hinglish tweets.
DEFAULT_HASHTAGS = [
    "#nifty50",
    "#banknifty",
    "#sensex",
    "#intraday",
    "#stockmarket",
    "#sharemarket",
    "#stockstowatch",
    "#optiontrading",
    "#options",
    "#futures",
    "#fno",
    "#swingtrading",
    "#daytrading",
    "#priceaction",
    "#technicalanalysis",
    "#tradingview",
    "#nifty",
    "#bankniftyexpiry",
]


@dataclass
class Config:
    hashtags: list[str] = field(default_factory=lambda: list(DEFAULT_HASHTAGS))
    hours: int = 24                 # look-back window
    limit_per_tag: int = -1         # per-search-call cap; -1 = exhaust the window
    out: str = "data/tweets.parquet"
    accounts_db: str = "accounts.db"
    checkpoint: str = "data/checkpoint.json"
    flush_every: int = 500          # rows buffered before a Parquet write

    # --- run control (target-driven, lock-resilient) ---
    target_total_tweets: int = 2500     # stop as soon as this many UNIQUE tweets exist
    wait_interval: float = 30.0         # seconds between re-checks while all accounts locked
    max_wait_time: float | None = 3600.0  # cap on a SINGLE lock-wait episode; None = wait forever
    max_runtime: float | None = None       # hard wall-clock cap for the whole run; None = no cap
