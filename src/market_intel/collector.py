"""Async acquisition: hashtags -> deduped, streamed Parquet.

twscrape hits X's internal GraphQL SearchTimeline endpoint and locks an account
per-queue when it hits a rate limit. This collector treats a lock as "wait and
resume", never as "stop", and finishes when `target_total_tweets` unique tweets
exist (or a runtime/wait budget is hit) -- it does not terminate early on a lock.

Unchanged on purpose: the Parquet schema (schema.py), normalization
(normalize.py), and the downstream contract (a single Parquet file at cfg.out).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow.parquet as pq

from .config import Config
from .normalize import tweet_to_record
from .schema import TWEET_SCHEMA, records_to_table

log = logging.getLogger("market_intel")


class _TargetReached(Exception):
    """Internal: requested unique-tweet count reached -> stop immediately."""


class _Stop(Exception):
    """Internal: a runtime/wait budget was hit -> stop cleanly."""


class ParquetSink:
    """Restart-safe, memory-bounded writer to a SINGLE Parquet file.

    Each flush atomically rewrites `path`: it streams the existing row groups
    into a temp file, appends the buffered batch, then os.replace()s it in. The
    output file is therefore always complete and valid -- a crash never corrupts
    it and never loses previously-flushed rows. Peak memory stays bounded to one
    row group + the buffer, so the 10x path is unaffected.
    """

    def __init__(self, path: str, schema=TWEET_SCHEMA, flush_every: int = 500):
        self.path = Path(path)
        self.schema = schema
        self.flush_every = flush_every
        self._buf: list[dict] = []
        self.written = 0

    def add(self, record: dict) -> None:
        self._buf.append(record)
        if len(self._buf) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        writer = pq.ParquetWriter(tmp, self.schema, compression="zstd")
        try:
            if self.path.exists():  # carry forward everything already collected
                src = pq.ParquetFile(self.path)
                for i in range(src.num_row_groups):
                    writer.write_table(src.read_row_group(i))
            writer.write_table(records_to_table(self._buf, self.schema))
        finally:
            writer.close()
        os.replace(tmp, self.path)  # atomic swap; POSIX rename
        self.written += len(self._buf)
        self._buf.clear()

    def close(self) -> None:
        self.flush()


def _load_seen(out_path: Path) -> set[int]:
    """Authoritative resume state = tweet ids already in the output file.

    Deriving `seen` from the actual data (not a side file) means a lost or stale
    checkpoint self-heals and a restart can neither re-collect nor drop rows.
    Reads one row group at a time -> memory-bounded even for the 10x file.
    """
    seen: set[int] = set()
    if out_path.exists():
        pf = pq.ParquetFile(out_path)
        for i in range(pf.num_row_groups):
            ids = pf.read_row_group(i, columns=["tweet_id"]).column("tweet_id").to_pylist()
            seen.update(x for x in ids if x is not None)
    return seen


def _load_drained(path: str) -> set[str]:
    """Hashtags whose SearchTimeline was fully exhausted in a previous run.
    Missing key / missing file / corrupt json -> empty (safe: they'll be retried
    once, then re-marked on exhaustion)."""
    p = Path(path)
    if p.exists():
        try:
            return set(json.loads(p.read_text()).get("drained_queries", []))
        except Exception:  # noqa: BLE001
            log.warning("checkpoint unreadable, treating no queries as drained: %s", path)
    return set()


def _save_checkpoint(path: str, seen: set[int], drained: set[str]) -> None:
    """checkpoint.json holds resume metadata: a seen_count mirror (the seen set
    itself is rebuilt from the Parquet file) and the persistent drained-query
    list. Written atomically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({"seen_count": len(seen), "drained_queries": sorted(drained)}))
    os.replace(tmp, p)


async def _wait_for_account(cfg: Config, start: float, queue: str, pool) -> bool:
    """Block until an account is free again. Returns False if a budget was hit."""
    waited = 0.0
    while True:
        if cfg.max_runtime is not None and (time.monotonic() - start) >= cfg.max_runtime:
            log.warning("max_runtime reached while waiting for an account")
            return False
        if cfg.max_wait_time is not None and waited >= cfg.max_wait_time:
            log.warning("max_wait_time %.0fs exceeded waiting for an account", cfg.max_wait_time)
            return False

        eta = await pool.next_available_at(queue)  # "now" | "HH:MM:SS" | None
        if eta == "now":
            return True

        log.info("all accounts locked for %s; next ~%s; sleeping %.0fs (waited %.0fs)",
                 queue, eta or "unknown", cfg.wait_interval, waited)
        await asyncio.sleep(cfg.wait_interval)
        waited += cfg.wait_interval

        if eta is None:
            # No lock recorded but the search still failed (e.g. inactive account).
            # We slept once already, so retrying can't hot-loop; max_runtime bounds it.
            return True


async def collect(cfg: Config, api=None) -> int:
    """Collect until `cfg.target_total_tweets` unique tweets exist.

    `api` is injectable for testing; production passes None and a real twscrape
    client is built. Backward compatible with the previous collect(cfg) call.
    """
    from twscrape import API, AccountsPool, NoAccountError
    from twscrape.api import OP_SearchTimeline

    queue = OP_SearchTimeline.split("/")[-1]  # "SearchTimeline" -- not hardcoded

    if api is None:
        pool = AccountsPool(cfg.accounts_db)
        # raise the moment all accounts are locked so WE own the waiting + budgets
        api = API(pool, raise_when_no_account=True, wait_timeout=0.0)
    else:
        pool = api.pool

    out = Path(cfg.out)
    seen = _load_seen(out)              # authoritative resume (rebuilt from Parquet)
    drained = _load_drained(cfg.checkpoint)  # persistent exhausted-query state
    _save_checkpoint(cfg.checkpoint, seen, drained)
    sink = ParquetSink(out, TWEET_SCHEMA, cfg.flush_every)

    target = cfg.target_total_tweets
    total = len(seen)
    start = time.monotonic()

    if total >= target:  # requirement 4: never over-collect
        log.info("already have %d >= target %d; nothing to do", total, target)
        return total

    end_ts = datetime.now(timezone.utc)
    start_ts = end_ts - timedelta(hours=cfg.hours)
    since, until = int(start_ts.timestamp()), int(end_ts.timestamp())

    # Skip any hashtag already exhausted in a previous run; never query it again.
    pending = [tag for tag in cfg.hashtags if tag not in drained]
    if drained:
        log.info("skipping %d drained query(ies): %s", len(drained), sorted(drained))
    if not pending:
        log.warning("all queries already drained; %d/%d unique, no queries left", total, target)

    def out_of_runtime() -> bool:
        return cfg.max_runtime is not None and (time.monotonic() - start) >= cfg.max_runtime

    try:
        while total < target and pending:
            if out_of_runtime():
                log.warning("max_runtime reached at %d/%d", total, target)
                break
            blocked = False

            for tag in list(pending):
                if total >= target:
                    break
                if out_of_runtime():
                    raise _Stop
                q = f"{tag} since_time:{since} until_time:{until}"
                log.info("querying %s (have %d/%d unique)", tag, total, target)
                try:
                    async for tw in api.search(q, limit=cfg.limit_per_tag):
                        if out_of_runtime():
                            raise _Stop
                        tid = int(tw.id)
                        if tid in seen:
                            continue  # O(1) dedup; also skips re-walked prefix on resume
                        seen.add(tid)
                        try:
                            sink.add(tweet_to_record(tw, query=tag))
                        except Exception as e:  # noqa: BLE001
                            log.warning("normalize failed id=%s: %s", tid, e)
                            seen.discard(tid)  # not stored -> leave it collectable later
                            continue
                        total += 1
                        if total >= target:
                            raise _TargetReached  # requirement 4: stop the instant we hit it
                    # SearchTimeline exhausted with no lock/interrupt -> drained for good.
                    # (Ctrl+C, NoAccountError, _Stop, and crashes all raise before here,
                    #  so an interrupted tag is never marked -- requirement 4.)
                    pending.remove(tag)
                    drained.add(tag)
                    log.info("%s drained (unique total=%d); won't be queried again", tag, total)
                except NoAccountError:
                    blocked = True
                    sink.flush()
                    _save_checkpoint(cfg.checkpoint, seen, drained)
                    if not await _wait_for_account(cfg, start, queue, pool):
                        raise _Stop
                    break  # resume: restart the pass; dedup skips what we already have
                except (_TargetReached, _Stop):
                    raise
                except Exception as e:  # noqa: BLE001 - transient net/parse; keep going
                    log.error("search error on %s: %s", tag, e)
                finally:
                    sink.flush()
                    _save_checkpoint(cfg.checkpoint, seen, drained)

            if total >= target:
                break
            if not blocked and not pending:
                # a full pass drained every tag and we're still short: the window
                # simply has no more tweets. Not a failure, and not worth spinning.
                log.warning("all queries drained at %d/%d; window has no more tweets",
                            total, target)
                break

    except _TargetReached:
        log.info("target %d reached", target)
    except _Stop:
        log.info("stopping on budget at %d/%d", total, target)
    finally:
        sink.close()
        _save_checkpoint(cfg.checkpoint, seen, drained)

    log.info("DONE: %d unique tweets in %s", len(seen), cfg.out)
    return len(seen)


def _opt(v: float) -> float | None:
    """CLI convention: <= 0 means 'unlimited' (None)."""
    return None if v is not None and v <= 0 else v


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect Indian-market tweets to Parquet.")
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--limit-per-tag", type=int, default=-1, help="per-call cap; -1 = exhaust window")
    ap.add_argument("--out", default="data/tweets.parquet")
    ap.add_argument("--db", default="accounts.db")
    ap.add_argument("--checkpoint", default="data/checkpoint.json")
    # run-control knobs
    ap.add_argument("--target", type=int, default=2500, dest="target_total_tweets")
    ap.add_argument("--wait-interval", type=float, default=30.0)
    ap.add_argument("--max-wait-time", type=float, default=3600.0, help="per lock episode; <=0 = unlimited")
    ap.add_argument("--max-runtime", type=float, default=0.0, help="whole-run cap (s); <=0 = unlimited")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )

    cfg = Config(
        hours=args.hours,
        limit_per_tag=args.limit_per_tag,
        out=args.out,
        accounts_db=args.db,
        checkpoint=args.checkpoint,
        target_total_tweets=args.target_total_tweets,
        wait_interval=args.wait_interval,
        max_wait_time=_opt(args.max_wait_time),
        max_runtime=_opt(args.max_runtime),
    )
    n = asyncio.run(collect(cfg))
    print(f"collected {n} unique tweets -> {cfg.out}")


if __name__ == "__main__":
    main()
