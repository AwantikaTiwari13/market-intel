"""Stage 1 — finance-aware preprocessing for the Market Intelligence Pipeline.

Consumes the frozen acquisition output (``content_clean`` is already NFC-normalised
with emoji / Devanagari preserved and entities pre-extracted) and produces, in a
single pass, the two representations the rest of the pipeline needs:

* ``text_sentiment`` — faithful, sentiment-ready text (URL/mention placeholders,
  finance terms canonicalised, but casing / punctuation / negation / raw emoji
  preserved; never lowercased, stopworded, stemmed, or lemmatised).
* ``tokens`` / ``text_tfidf`` — a normalised TF-IDF token stream (lowercased,
  finance-aware stopwords removed, hashtags split, cashtags/finance terms kept as
  canonical tokens, emoji demojised to words).

plus structural features (``caps_ratio``, entity counts, ``emoji_list``) and
dedup annotation (``content_hash``, ``duplicate_count``).

The acquisition layer is frozen: this module only *reads* ``data/tweets.parquet``
and writes a new ``data/preprocessed.parquet`` with every original column
preserved and the new columns appended. It never re-does Unicode normalisation
and never mutates acquisition code.

Design notes: no spaCy, stemming, lemmatisation, transliteration, multiprocessing,
batching, resumption, or LSH — by design (see the finalised Stage 1 review).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import emoji
import polars as pl
from nltk.tokenize import TweetTokenizer

log = logging.getLogger("preprocess")

# --------------------------------------------------------------------------- #
# Paths / constants
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "tweets.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "preprocessed.parquet"
DEFAULT_FINANCE_TERMS = PROJECT_ROOT / "resources" / "finance_terms.json"
DEFAULT_STOPWORDS = PROJECT_ROOT / "resources" / "stopwords_finance.txt"

URL_TOKEN = "<URL>"
USER_TOKEN = "<USER>"


def _int_to_letters(n: int) -> str:
    """Encode a non-negative int as lowercase letters (0->a, 25->z, 26->ba)."""
    out = ""
    while True:
        n, r = divmod(n, 26)
        out = chr(97 + r) + out
        if n == 0:
            break
        n -= 1
    return out


def _cashtag_sentinel(i: int) -> str:
    """All-letter placeholder that survives TweetTokenizer + reduce_len intact."""
    return f"zzcashtag{_int_to_letters(i)}zz"

# Directional / negation / sentiment words that must NEVER be dropped as
# stopwords, whatever a stopword file says. These carry the signal downstream
# sentiment and TF-IDF depend on.
ALLOWLIST: frozenset[str] = frozenset({
    "buy", "sell", "long", "short", "call", "put", "up", "down",
    "no", "not", "never", "none", "cannot", "dont", "cant", "wont",
    "bull", "bear", "bullish", "bearish", "gain", "loss", "profit",
    "above", "below", "over", "under", "against", "high", "low",
    "support", "resistance", "target", "stop", "hold", "breakout",
    "rally", "crash", "dump", "pump", "green", "red", "moon", "rocket",
})

# Compiled entity patterns (Python re is Unicode-aware by default).
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<![\w@])@(\w{1,30})")
_HASHTAG_RE = re.compile(r"(?<![\w&])#(\w+)")
_CASHTAG_RE = re.compile(r"(?<![\w$])\$([A-Za-z][A-Za-z0-9_]*)")
_WS_RE = re.compile(r"\s+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


# --------------------------------------------------------------------------- #
# Configuration / output record
# --------------------------------------------------------------------------- #

@dataclass
class PreprocessConfig:
    """All knobs for a preprocessing run. No global state — inject everywhere."""

    input_path: Path = DEFAULT_INPUT
    output_path: Path = DEFAULT_OUTPUT
    text_column: str = "content_clean"
    finance_terms_path: Path = DEFAULT_FINANCE_TERMS
    stopwords_path: Path = DEFAULT_STOPWORDS
    split_hashtags: bool = True
    demojize_for_tfidf: bool = True
    url_token: str = URL_TOKEN
    user_token: str = USER_TOKEN
    log_level: str = "INFO"


@dataclass
class ProcessedTweet:
    """Per-tweet preprocessing output (the unit-test seam)."""

    text_sentiment: str
    tokens: list[str]
    text_tfidf: str
    content_hash: str
    emoji_list: list[str]
    caps_ratio: float
    n_urls: int
    n_mentions: int
    n_hashtags: int
    n_cashtags: int
    duplicate_count: int = 1  # filled at dataset level in process_frame


# --------------------------------------------------------------------------- #
# Domain resources
# --------------------------------------------------------------------------- #

@dataclass
class FinanceTerms:
    """Finance vocabulary: protected abbreviations, variant->canonical aliases,
    ticker aliases, and a hashtag-split dictionary."""

    protected: frozenset[str]                 # canonical UPPER forms
    aliases: dict[str, str]                    # UPPER variant -> canonical
    ticker_aliases: dict[str, str]             # lower symbol/word -> UPPER ticker
    hashtag_vocab: frozenset[str]              # lowercase split dictionary
    _alias_re: re.Pattern[str] | None = field(default=None, repr=False)

    @classmethod
    def load(cls, path: Path) -> "FinanceTerms":
        """Load and index the finance-term resource file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        protected = frozenset(t.upper() for t in data.get("protected_terms", []))
        aliases = {k.upper(): v.upper() for k, v in data.get("aliases", {}).items()}
        ticker = {k.lower(): v.upper() for k, v in data.get("ticker_aliases", {}).items()}
        vocab = frozenset(w.lower() for w in data.get("hashtag_vocab", []))
        alias_re = None
        if aliases:
            keys = sorted(aliases, key=len, reverse=True)  # longest first
            alias_re = re.compile(
                r"(?<![\w])(" + "|".join(re.escape(k) for k in keys) + r")(?![\w])",
                re.IGNORECASE,
            )
        log.info("loaded finance terms: %d protected, %d aliases, %d tickers, %d vocab",
                 len(protected), len(aliases), len(ticker), len(vocab))
        return cls(protected, aliases, ticker, vocab, alias_re)

    def canonicalize_aliases(self, text: str) -> str:
        """Rewrite variant spellings (F&O, FnO -> FNO) to their canonical form."""
        if self._alias_re is None:
            return text
        return self._alias_re.sub(lambda m: self.aliases[m.group(1).upper()], text)

    def canonical_ticker(self, symbol: str) -> str:
        """Uppercase-canonicalise a cashtag symbol, applying known aliases."""
        return self.ticker_aliases.get(symbol.lower(), symbol.upper())

    def is_protected(self, token: str) -> bool:
        """True if the token (or its alias) is a protected finance abbreviation."""
        upper = token.upper()
        return upper in self.protected or self.aliases.get(upper, "") in self.protected


@dataclass
class StopwordSet:
    """Finance-aware stopword set. Removal is gated by an allowlist and the
    finance protected set so signal words are never dropped."""

    words: frozenset[str]
    protected_lower: frozenset[str]

    @classmethod
    def load(cls, path: Path, protected_lower: frozenset[str]) -> "StopwordSet":
        raw = Path(path).read_text(encoding="utf-8").splitlines()
        words = frozenset(
            line.strip().lower()
            for line in raw
            if line.strip() and not line.lstrip().startswith("#")
        )
        log.info("loaded %d stopwords", len(words))
        return cls(words, protected_lower)

    def should_remove(self, token: str) -> bool:
        """Remove only genuine stopwords that are neither allowlisted nor protected."""
        return token in self.words and token not in ALLOWLIST and token not in self.protected_lower


# --------------------------------------------------------------------------- #
# Structural feature helpers
# --------------------------------------------------------------------------- #

class FeatureExtractor:
    """Cheap structural signals computed from the original text."""

    @staticmethod
    def caps_ratio(text: str) -> float:
        """Uppercase share of alphabetic characters (a shouting/spam signal)."""
        letters = [c for c in text if c.isalpha()]
        if not letters:
            return 0.0
        caps = sum(1 for c in letters if c.isupper())
        return round(caps / len(letters), 4)

    @staticmethod
    def emoji_list(text: str) -> list[str]:
        """Ordered list of emoji occurrences (grapheme-aware, ZWJ-safe)."""
        return [e["emoji"] for e in emoji.emoji_list(text)]


# --------------------------------------------------------------------------- #
# Duplicate detection (exact, hash-based)
# --------------------------------------------------------------------------- #

class DuplicateDetector:
    """Exact content-level dedup annotation. Flags, never deletes."""

    @staticmethod
    def content_hash(text: str) -> str:
        """SHA-1 of casefolded, whitespace-collapsed text (exact copypasta key)."""
        norm = _WS_RE.sub(" ", text.casefold()).strip()
        return hashlib.sha1(norm.encode("utf-8")).hexdigest()

    @staticmethod
    def duplicate_counts(hashes: list[str]) -> list[int]:
        """Map each row to the number of rows sharing its content hash."""
        counts = Counter(hashes)
        return [counts[h] for h in hashes]


# --------------------------------------------------------------------------- #
# Core tokenizer
# --------------------------------------------------------------------------- #

class FinanceTokenizer:
    """Protect-then-split tokenizer producing the sentiment text and TF-IDF tokens.

    Order (shared prefix, then late branch): HTML-unescape -> mask URLs -> mask
    mentions -> canonicalise finance aliases -> canonicalise cashtags -> [branch].
    Destructive ops (lowercase, stopword removal, demojize) touch only the TF-IDF
    branch; the sentiment branch keeps case, punctuation, negation and raw emoji.
    """

    def __init__(self, finance: FinanceTerms, stopwords: StopwordSet, cfg: PreprocessConfig):
        self.finance = finance
        self.stopwords = stopwords
        self.cfg = cfg
        self._tt = TweetTokenizer(preserve_case=True, reduce_len=True, strip_handles=False)

    # -- shared prefix ---------------------------------------------------- #

    def _mask_entities(self, text: str) -> str:
        text = _URL_RE.sub(self.cfg.url_token, text)
        text = _MENTION_RE.sub(self.cfg.user_token, text)
        return text

    def _canonicalize(self, text: str) -> str:
        text = self.finance.canonicalize_aliases(text)
        text = _CASHTAG_RE.sub(lambda m: "$" + self.finance.canonical_ticker(m.group(1)), text)
        return _WS_RE.sub(" ", text).strip()

    # -- hashtag splitting ------------------------------------------------ #

    def _greedy_split(self, s: str) -> list[str]:
        """Segment a lowercase string using the hashtag vocabulary (longest-first)."""
        parts: list[str] = []
        i, n = 0, len(s)
        while i < n:
            match = None
            for j in range(n, i, -1):
                if s[i:j] in self.finance.hashtag_vocab:
                    match = s[i:j]
                    break
            if match is None:
                parts.append(s[i:])
                break
            parts.append(match)
            i += len(match)
        return parts

    def split_hashtag(self, tag: str) -> list[str]:
        """`BankNifty` -> [banknifty, bank, nifty]; abbreviations stay atomic."""
        atomic = tag.lower()
        if self.finance.is_protected(tag) or (tag.isupper() and len(tag) <= 6):
            return [atomic]
        if not self.cfg.split_hashtags:
            return [atomic]
        camel = _CAMEL_RE.findall(tag)
        parts = [p.lower() for p in camel] if len(camel) > 1 else self._greedy_split(atomic)
        result = [atomic]
        for p in parts:
            if len(p) >= 2 and p.isalpha() and p != atomic and p not in result:
                result.append(p)
        return result

    # -- branch A: sentiment text ----------------------------------------- #

    def to_sentiment_text(self, canonical: str) -> str:
        """Faithful text for VADER: placeholders + canonical terms, everything
        else (case, emoji, punctuation, negation) preserved."""
        return canonical

    # -- branch B: TF-IDF tokens ------------------------------------------ #

    def to_tokens(self, canonical: str) -> list[str]:
        """Normalised token stream for TF-IDF."""
        text = canonical.replace(self.cfg.url_token, " ").replace(self.cfg.user_token, " ")

        # Protect cashtags from the tokenizer, remembering their canonical token.
        sentinels: dict[str, str] = {}
        def _protect(m: re.Match[str]) -> str:
            key = _cashtag_sentinel(len(sentinels))
            sentinels[key] = "$" + m.group(1).lower()
            return f" {key} "
        text = _CASHTAG_RE.sub(_protect, text)

        # Demojize to words (📈 -> "chart increasing") so emoji become countable.
        if self.cfg.demojize_for_tfidf:
            text = emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ")

        tokens: list[str] = []
        for raw in self._tt.tokenize(text):
            if raw in sentinels:
                tokens.append(sentinels[raw])          # restored cashtag token
                continue
            if raw.startswith("#") and len(raw) > 1:
                for sub in self.split_hashtag(raw[1:]):
                    if not self.stopwords.should_remove(sub):
                        tokens.append(sub)
                continue
            low = raw.lower()
            if not any(ch.isalnum() for ch in low):     # drop pure punctuation
                continue
            if self.stopwords.should_remove(low):
                continue
            tokens.append(low)
        return tokens

    # -- full per-tweet pass ---------------------------------------------- #

    def process(self, text: str) -> ProcessedTweet:
        """Run the full pipeline on one tweet's text."""
        text = text or ""
        unescaped = html.unescape(text)

        n_urls = len(_URL_RE.findall(unescaped))
        n_mentions = len(_MENTION_RE.findall(unescaped))
        n_hashtags = len(_HASHTAG_RE.findall(unescaped))
        n_cashtags = len(_CASHTAG_RE.findall(unescaped))

        masked = self._mask_entities(unescaped)
        canonical = self._canonicalize(masked)

        tokens = self.to_tokens(canonical)
        return ProcessedTweet(
            text_sentiment=self.to_sentiment_text(canonical),
            tokens=tokens,
            text_tfidf=" ".join(tokens),
            content_hash=DuplicateDetector.content_hash(text),
            emoji_list=FeatureExtractor.emoji_list(text),
            caps_ratio=FeatureExtractor.caps_ratio(text),
            n_urls=n_urls,
            n_mentions=n_mentions,
            n_hashtags=n_hashtags,
            n_cashtags=n_cashtags,
        )


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #

class Preprocessor:
    """Composes the resources + tokenizer and runs the dataset-level pass."""

    NEW_COLUMNS = (
        "text_sentiment", "tokens", "text_tfidf", "content_hash", "duplicate_count",
        "emoji_list", "caps_ratio", "n_urls", "n_mentions", "n_hashtags", "n_cashtags",
    )

    def __init__(self, cfg: PreprocessConfig, finance: FinanceTerms, stopwords: StopwordSet):
        self.cfg = cfg
        self.tokenizer = FinanceTokenizer(finance, stopwords, cfg)

    def process_text(self, text: str) -> ProcessedTweet:
        """Pure per-tweet entry point (duplicate_count is dataset-level, left at 1)."""
        return self.tokenizer.process(text)

    def process_frame(self, df: pl.DataFrame) -> pl.DataFrame:
        """Add the Stage 1 columns to a frame, preserving all existing columns."""
        if self.cfg.text_column not in df.columns:
            raise KeyError(f"text column '{self.cfg.text_column}' not in dataset")
        collisions = [c for c in self.NEW_COLUMNS if c in df.columns]
        if collisions:
            raise ValueError(f"output columns already present: {collisions}")

        results = [self.process_text(t or "") for t in df[self.cfg.text_column].to_list()]
        hashes = [r.content_hash for r in results]
        dup_counts = DuplicateDetector.duplicate_counts(hashes)

        return df.with_columns([
            pl.Series("text_sentiment", [r.text_sentiment for r in results], dtype=pl.Utf8),
            pl.Series("tokens", [r.tokens for r in results], dtype=pl.List(pl.Utf8)),
            pl.Series("text_tfidf", [r.text_tfidf for r in results], dtype=pl.Utf8),
            pl.Series("content_hash", hashes, dtype=pl.Utf8),
            pl.Series("duplicate_count", dup_counts, dtype=pl.Int64),
            pl.Series("emoji_list", [r.emoji_list for r in results], dtype=pl.List(pl.Utf8)),
            pl.Series("caps_ratio", [r.caps_ratio for r in results], dtype=pl.Float64),
            pl.Series("n_urls", [r.n_urls for r in results], dtype=pl.Int64),
            pl.Series("n_mentions", [r.n_mentions for r in results], dtype=pl.Int64),
            pl.Series("n_hashtags", [r.n_hashtags for r in results], dtype=pl.Int64),
            pl.Series("n_cashtags", [r.n_cashtags for r in results], dtype=pl.Int64),
        ])

    def run(self) -> Path:
        """Load input parquet, preprocess, write output parquet, return its path."""
        log.info("reading %s", self.cfg.input_path)
        df = pl.read_parquet(self.cfg.input_path)
        log.info("loaded %d rows", df.height)

        out = self.process_frame(df)

        n_dupes = int((out["duplicate_count"] > 1).sum())
        n_emoji = int((out["emoji_list"].list.len() > 0).sum())
        log.info("processed %d rows | %d in duplicate groups | %d with emoji",
                 out.height, n_dupes, n_emoji)

        self.cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
        out.write_parquet(self.cfg.output_path, compression="zstd")
        log.info("wrote %s (%d columns)", self.cfg.output_path, len(out.columns))
        return self.cfg.output_path


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def load_finance_terms(path: Path = DEFAULT_FINANCE_TERMS) -> FinanceTerms:
    """Load the finance-term resource."""
    return FinanceTerms.load(path)


def build_stopwords(path: Path = DEFAULT_STOPWORDS,
                    finance: FinanceTerms | None = None) -> StopwordSet:
    """Load the finance-aware stopword set (protected terms are never removed)."""
    protected_lower = frozenset(t.lower() for t in (finance.protected if finance else ()))
    return StopwordSet.load(path, protected_lower)


def make_preprocessor(cfg: PreprocessConfig) -> Preprocessor:
    """Build a fully-wired Preprocessor from a config."""
    finance = load_finance_terms(cfg.finance_terms_path)
    stopwords = build_stopwords(cfg.stopwords_path, finance)
    return Preprocessor(cfg, finance, stopwords)


def preprocess_text(text: str, cfg: PreprocessConfig | None = None) -> ProcessedTweet:
    """Preprocess a single string (convenience wrapper)."""
    return make_preprocessor(cfg or PreprocessConfig()).process_text(text)


def preprocess_dataset(input_path: Path = DEFAULT_INPUT,
                       output_path: Path = DEFAULT_OUTPUT,
                       cfg: PreprocessConfig | None = None) -> Path:
    """Preprocess a whole parquet dataset and write the result."""
    cfg = cfg or PreprocessConfig()
    cfg.input_path, cfg.output_path = Path(input_path), Path(output_path)
    return make_preprocessor(cfg).run()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 — finance-aware preprocessing.")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--text-column", default="content_clean")
    p.add_argument("--finance-terms", type=Path, default=DEFAULT_FINANCE_TERMS)
    p.add_argument("--stopwords", type=Path, default=DEFAULT_STOPWORDS)
    p.add_argument("--no-split-hashtags", action="store_true", help="keep hashtags atomic")
    p.add_argument("--no-demojize", action="store_true", help="drop emoji from TF-IDF tokens")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )
    cfg = PreprocessConfig(
        input_path=args.input,
        output_path=args.output,
        text_column=args.text_column,
        finance_terms_path=args.finance_terms,
        stopwords_path=args.stopwords,
        split_hashtags=not args.no_split_hashtags,
        demojize_for_tfidf=not args.no_demojize,
        log_level=args.log_level,
    )
    if not cfg.input_path.exists():
        log.error("input parquet not found: %s", cfg.input_path)
        return 2
    try:
        out = make_preprocessor(cfg).run()
    except Exception:  # noqa: BLE001
        log.exception("preprocessing failed")
        return 1
    print(f"preprocessed -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
