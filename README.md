# Market Intelligence Pipeline

A production-quality, end-to-end pipeline that turns Indian-market discussion on
X (Twitter) into quantitative, engagement-weighted sentiment signals with
statistical confidence intervals and publication-quality figures.

---

## 1. Project Overview

The pipeline collects finance tweets (Nifty, Bank Nifty, Sensex, options/F&O,
intraday, etc.), cleans and tokenises them in a finance-aware way, builds a
TF-IDF representation, scores each tweet with a finance-extended sentiment model,
aggregates sentiment by hour / hashtag / instrument with bootstrap confidence
intervals, and renders a set of figures. Every stage is an independently
executable, tested Python module that reads one Parquet file and writes the next,
so the whole system is reproducible and inspectable at every step.

## 2. Objectives

- Acquire finance-market tweets **without any paid or official API**.
- Preserve financial meaning through preprocessing (cashtags, `F&O`, CE/PE,
  emoji, Hinglish/Devanagari) rather than destroying it with generic NLP.
- Convert text into quantitative signals (TF-IDF + finance-aware sentiment).
- Weight signals by engagement and quantify uncertainty with bootstrap CIs.
- Deliver clean, typed, logged, tested, CLI-driven modules — no notebooks.

## 3. Dataset Description

The corpus is ~3,000 unique finance tweets collected from the last 24-hour window
across finance hashtags. Each tweet is stored with a stable, explicit schema
(21 acquisition columns), including:

- **Identity / text:** `tweet_id`, `username`, `content_raw`, `content_clean`, `lang`
- **Time:** `created_at_utc`, `ist_hour`
- **Engagement:** `like_count`, `retweet_count`, `reply_count`, `quote_count`,
  `view_count`, `bookmark_count`, `user_followers`
- **Entities:** `hashtags`, `cashtags`, `mentions` (list columns)
- **Flags / provenance:** `is_retweet`, `is_quote`, `reply_to_tweet_id`, `collected_query`

`content_clean` is already NFC-normalised with emoji and Devanagari preserved and
zero-width spaces stripped — later stages consume this, they never re-normalise.

## 4. Complete Pipeline Overview

```
Acquisition  ─►  tweets.parquet
Stage 0  verify_dataset.py        ─►  reports/dataset_report.md   (integrity gate)
Stage 1  preprocess.py            ─►  preprocessed.parquet
Stage 2  feature_engineering.py   ─►  features.parquet  +  reports/top_terms.csv
Stage 3  sentiment.py             ─►  sentiment.parquet
Stage 4  aggregate.py             ─►  aggregated.parquet
Stage 5  visualize.py             ─►  plots/*.png
```

Each stage **preserves all upstream columns** and appends its own, so the final
Parquet files are strict supersets of the earlier ones.

## 5. Architecture Diagram

```
                         ┌─────────────────────────┐
   X (Twitter)  ────────►│  Acquisition (twscrape)  │
   internal GraphQL      │  cookie auth · dedup ·   │
                         │  drained-query resume    │
                         └────────────┬─────────────┘
                                      │  tweets.parquet
                                      ▼
   ┌──────────────┐   report   ┌──────────────────────┐
   │  Stage 0     │◄───────────│  Dataset verification │
   │  integrity   │   .md      └──────────┬───────────┘
   └──────────────┘                       │ (gates on critical failures)
                                          ▼
                         ┌─────────────────────────────────┐
                         │  Stage 1  Preprocessing          │
                         │  URL/@ mask · cashtag protect ·  │
                         │  hashtag split · emoji · dedup   │
                         │  → text_sentiment / tokens       │
                         └────────────────┬────────────────┘
                                          │  preprocessed.parquet
                                          ▼
                         ┌─────────────────────────────────┐
                         │  Stage 2  TF-IDF features        │──► reports/top_terms.csv
                         │  per-doc stats + top terms       │
                         └────────────────┬────────────────┘
                                          │  features.parquet
                                          ▼
                         ┌─────────────────────────────────┐
                         │  Stage 3  Finance sentiment      │
                         │  VADER + finance/emoji overlays  │
                         │  + engagement weighting          │
                         └────────────────┬────────────────┘
                                          │  sentiment.parquet
                                          ▼
                         ┌─────────────────────────────────┐
                         │  Stage 4  Aggregation + CIs      │
                         │  hour · hashtag · cashtag        │
                         │  bootstrap 95% CI                │
                         └────────────────┬────────────────┘
                                          │  aggregated.parquet
                                          ▼
                         ┌─────────────────────────────────┐
                         │  Stage 5  Visualization (mpl)    │──► plots/*.png
                         └─────────────────────────────────┘
```

## 6. Technologies Used

- **Python 3.10+**
- **polars** / **pyarrow** — dataframe engine and Parquet I/O
- **twscrape** — X internal-GraphQL acquisition (no paid API)
- **nltk** (`TweetTokenizer`) + **emoji** — finance-aware tokenisation
- **scikit-learn** (`TfidfVectorizer`), **numpy**, **scipy** — feature engineering
- **vaderSentiment** — base sentiment engine
- **matplotlib** — figures (no seaborn)
- **pytest** — unit / integration tests

## 7. Installation

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .                     # installs the package + console entrypoint
pip install -r requirements.txt
```

Installing the package (`pip install -e .`) puts `market_intel` on the path so
every stage can be run with `python -m market_intel.<stage>`. No NLTK/VADER
corpora downloads are required — the lexicons ship with their packages.

## 8. How to Run Every Stage

```bash
# Acquisition (needs a throwaway X account; see below) -> data/tweets.parquet
twscrape add_cookie <handle> "auth_token=...; ct0=..."
collect-tweets --target 2500 --out data/tweets.parquet

# Stage 0 — dataset verification (exits non-zero on critical integrity failures)
python scripts/verify_dataset.py

# Stage 1 — finance-aware preprocessing
python -m market_intel.preprocess

# Stage 2 — TF-IDF feature engineering
python -m market_intel.feature_engineering

# Stage 3 — finance-aware sentiment
python -m market_intel.sentiment

# Stage 4 — aggregation + bootstrap CIs
python -m market_intel.aggregate --bootstrap-iterations 1000 --seed 42

# Stage 5 — visualization
python -m market_intel.visualize
```

Every command exposes `--help`, `--input`, `--output`/`--output-dir`, and
`--log-level`. Acquisition is only required to produce `tweets.parquet`; given
that file, Stages 0–5 run without any external services.

## 9. Generated Parquet Files

| File | Produced by | Contents |
| --- | --- | --- |
| `data/tweets.parquet` | Acquisition | Raw collected tweets, 21-column schema (identity, text, time, engagement, entities). |
| `data/preprocessed.parquet` | Stage 1 | All tweet columns **+** `text_sentiment`, `tokens`, `text_tfidf`, `content_hash`, `duplicate_count`, `emoji_list`, `caps_ratio`, `n_urls`, `n_mentions`, `n_hashtags`, `n_cashtags`. |
| `data/features.parquet` | Stage 2 | All preprocessed columns **+** `doc_length`, `tfidf_nnz`, `tfidf_sum`, `tfidf_max`, `tfidf_top_terms`. |
| `data/sentiment.parquet` | Stage 3 | All feature columns **+** `sentiment_score`, `sentiment_label`, `finance_score`, `emoji_score`, `engagement_weight`, `weighted_sentiment`. |
| `data/aggregated.parquet` | Stage 4 | Long-format group table: `dimension`, `group`, `tweet_count`, `mean_sentiment`, `mean_weighted_sentiment`, `mean_engagement_weight`, `positive_count`, `neutral_count`, `negative_count`, `positive_ratio`, `negative_ratio`, `ci_lower`, `ci_upper`. |

Additional artifacts: `reports/dataset_report.md` (Stage 0), `reports/top_terms.csv`
(Stage 2), and `plots/*.png` (Stage 5).

## 10. Preprocessing Methodology (Stage 1)

Preprocessing produces **two representations from one pass**, because TF-IDF and
sentiment want opposite things:

- **`text_sentiment`** — faithful text for VADER: casing, punctuation, negation,
  and raw emoji preserved; URLs/mentions replaced by `<URL>` / `<USER>`; finance
  terms canonicalised. Never lowercased, stopworded, or stemmed.
- **`tokens` / `text_tfidf`** — normalised token stream for TF-IDF: lowercased,
  finance-aware stopwords removed, hashtags split, cashtags/finance terms kept as
  canonical tokens, emoji demojised to words.

Ordering protects high-value tokens *before* any destructive step: HTML-unescape
→ mask URLs → mask mentions → canonicalise finance aliases (`F&O` → `FNO`) →
canonicalise cashtags (`$reliance` → `$RELIANCE`) → then branch. Key decisions:

- **Cashtags** are protected from the tokenizer and kept distinct (`$reliance`),
  never merged into the plain word `reliance`.
- **Hashtags** are split (`#BankNifty` → `banknifty`, `bank`, `nifty`;
  `#stockstowatch` greedy-segmented) while abbreviations stay atomic (`#ATH`).
- **Finance abbreviations** (`CE`, `PE`, `F&O`, `SL`, …) are protected/canonicalised.
- **Emoji** are preserved raw for sentiment and demojised to words for TF-IDF.
- **Hinglish/Devanagari** is preserved (no transliteration).
- **Stopwords** are a finance-aware list; directional/negation words
  (`buy`, `sell`, `long`, `short`, `not`, `no`, …) are never removed.
- **Duplicates** are annotated (`content_hash`, `duplicate_count`), never deleted.

Resources: `resources/finance_terms.json` (protect + canonicalise + hashtag
vocabulary) and `resources/stopwords_finance.txt`.

## 11. TF-IDF Feature Engineering (Stage 2)

TF-IDF is built with scikit-learn's `TfidfVectorizer` over `text_tfidf`. Because
tokens are already normalised in Stage 1, the vectoriser tokenises on whitespace
(`tokenizer=str.split`, `lowercase=False`) instead of the default word pattern —
which would strip the `$` from cashtags and undo Stage 1. The stage computes:

- **Vocabulary size** and **average document length** (logged).
- **Global top terms** and **top terms per `collected_query`**, exported to
  `reports/top_terms.csv` (`scope`, `rank`, `term`, `score`, `doc_freq`).
- **Per-document features** appended to `features.parquet`: `doc_length`,
  `tfidf_nnz`, `tfidf_sum`, `tfidf_max`, `tfidf_top_terms`.

No matrix / vectoriser artifacts are persisted — the sparse matrix lives only in
memory during the run.

## 12. Sentiment Analysis Methodology (Stage 3)

VADER is the base engine, run on `text_sentiment`, made finance-aware three ways:

1. **Neutralisation** — finance-technical terms VADER mis-scores (`support`,
   `resistance`, `call`, `put`, `target`) are zeroed in its lexicon.
2. **Finance overlay** (`finance_score`) — a small bullish/bearish lexicon
   (English + romanised Hinglish + Devanagari) scored over `tokens`, `tanh`-squashed.
3. **Emoji overlay** (`emoji_score`) — a FinTwit emoji lexicon (🚀, 📈, 🐻, 📉…)
   scored over `emoji_list` (VADER gives 🚀 a flat 0).

Outputs per tweet:

- `sentiment_score = clamp(vader_base + 0.5·finance_score + 0.3·emoji_score)`
- `sentiment_label` ∈ {positive, neutral, negative} at ±0.05
- `engagement_weight = 1 + Σ wᵢ·log1p(countᵢ)` over likes / reposts / replies /
  quotes / views (log-compressed; zero-engagement → baseline 1.0)
- `weighted_sentiment = sentiment_score × engagement_weight`

No double counting: finance terms and finance emoji are *not* in VADER's lexicon,
so the base score does not already contain them.

## 13. Aggregation & Bootstrap Confidence Intervals (Stage 4)

Per-tweet scores are rolled up along three dimensions — `ist_hour`,
`collected_query`, and `cashtag` (multi-cashtag tweets are **exploded** and
symbols upper-cased so `$NIFTY`/`$nifty` merge). Output is a single long-format
table with a `dimension` discriminator. For each group it reports counts, label
breakdown, and mean sentiment / weighted sentiment / engagement weight.

A **95% bootstrap confidence interval** for the mean weighted sentiment is
computed by resampling each group's `weighted_sentiment` values with replacement
`B` times (default 1000) and taking the 2.5/97.5 percentiles of the resampled
means. Each group is seeded from `base_seed + hash(dimension:group)`, so intervals
are **reproducible** and independent of iteration order. Because Stage 1 flags
duplicates, spam copypasta doesn't masquerade as independent observations, which
keeps the intervals from being falsely narrow.

## 14. Visualization Summary (Stage 5)

Five publication-quality figures (matplotlib only, 300 dpi) written to `plots/`:

| File | Figure |
| --- | --- |
| `sentiment_distribution.png` | Bar chart of overall positive / neutral / negative counts. |
| `hourly_sentiment.png` | Mean weighted sentiment vs IST hour with a 95% CI band. |
| `sentiment_by_hashtag.png` | Horizontal bars per hashtag, sorted by sentiment. |
| `top_cashtags.png` | Top-20 cashtags by tweet count, coloured by mean weighted sentiment. |
| `engagement_vs_sentiment.png` | Scatter of mean engagement weight vs mean weighted sentiment. |

## 15. Scalability Discussion

The design was chosen to scale ~100× (≈300k tweets) without reversing decisions:

- **Acquisition** already checkpoints, resumes, dedupes by `tweet_id`, tracks
  drained queries, and rotates accounts — the pattern extends to more accounts /
  proxies and streamed Parquet writes.
- **Preprocessing** is deterministic and dependency-light (regex + `TweetTokenizer`,
  no spaCy / transliteration), so it parallelises cleanly across row groups; the
  duplicate detector is exact-hash now and LSH-ready for scale.
- **Feature engineering** can switch to `HashingVectorizer` to keep vocabulary
  off-heap; token normalisation is stable so hashing is safe.
- **Sentiment** is per-row and embarrassingly parallel.
- **Aggregation** uses vectorised polars group-bys; the bootstrap is bounded by
  `B` and can be capped or subsampled per group.
- **Visualization** plots aggregates, not raw tweets, so its cost is independent
  of corpus size.

At current scale the pipeline runs single-process by design (no batching /
multiprocessing), which keeps the code simple and reviewable.

## 16. Limitations

- **Acquisition fragility.** X rotates its internal GraphQL operations every few
  weeks; the scraper can require a library/version bump.
- **Sentiment is a weak, noisy signal.** FinTwit sentiment is often contrarian
  and spam-heavy; the pipeline builds the machinery correctly but makes no claim
  of predictive alpha.
- **Small lexicons.** The finance and emoji lexicons are deliberately small;
  coverage of long-tail slang and code-mixed terms is partial.
- **No transliteration.** Romanised and Devanagari Hindi are handled by lexicon
  coverage, not full language modelling.
- **Engagement-scaled axis.** `weighted_sentiment` (and its group means/CIs) lives
  on an engagement-scaled axis, not `[-1, 1]`; interpret it as a magnitude-aware
  signal, not a bounded sentiment score.

## 17. Future Work

- Replace the lexicon sentiment with a fine-tuned FinBERT-style model.
- Add a normalised engagement-weighted mean (`Σ wᵢsᵢ / Σ wᵢ`) on the `[-1, 1]`
  axis alongside the current weighted mean.
- Promote the duplicate detector to MinHash/LSH and add streamed, resumable
  preprocessing for the 100× path.
- Add a spam classifier consuming the structural signals already computed.
- Ticker-alias resolution so hashtags, cashtags, and free-text mentions of the
  same instrument aggregate together.

## 18. Project Directory Structure

```
market-intel/
├── data/
│   ├── tweets.parquet
│   ├── preprocessed.parquet
│   ├── features.parquet
│   ├── sentiment.parquet
│   └── aggregated.parquet
├── plots/
│   ├── sentiment_distribution.png
│   ├── hourly_sentiment.png
│   ├── sentiment_by_hashtag.png
│   ├── top_cashtags.png
│   └── engagement_vs_sentiment.png
├── reports/
│   ├── dataset_report.md
│   └── top_terms.csv
├── resources/
│   ├── finance_terms.json
│   └── stopwords_finance.txt
├── scripts/
│   └── verify_dataset.py
├── src/market_intel/
│   ├── __init__.py
│   ├── collector.py            # acquisition
│   ├── config.py               # acquisition config
│   ├── normalize.py            # acquisition text normalisation
│   ├── schema.py               # canonical Parquet schema
│   ├── preprocess.py           # Stage 1
│   ├── feature_engineering.py  # Stage 2
│   ├── sentiment.py            # Stage 3
│   ├── aggregate.py            # Stage 4
│   └── visualize.py            # Stage 5
├── tests/
│   ├── test_normalize.py
│   ├── test_preprocess.py
│   ├── test_feature_engineering.py
│   ├── test_sentiment.py
│   ├── test_aggregate.py
│   └── test_visualize.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 19. Reproduce the Entire Pipeline

```bash
# 0. environment
python -m venv .venv && source .venv/bin/activate
pip install -e . && pip install -r requirements.txt

# 1. (optional) acquire fresh data — otherwise use an existing data/tweets.parquet
twscrape add_cookie <handle> "auth_token=...; ct0=..."
collect-tweets --target 2500 --out data/tweets.parquet

# 2. run the analysis pipeline, Stage 0 -> Stage 5
python scripts/verify_dataset.py
python -m market_intel.preprocess
python -m market_intel.feature_engineering
python -m market_intel.sentiment
python -m market_intel.aggregate --bootstrap-iterations 1000 --seed 42
python -m market_intel.visualize

# 3. tests
pytest -q
```

Given `data/tweets.parquet`, steps in section 2 run sequentially with no manual
edits and regenerate every downstream Parquet, report, and figure.

## 20. Results Summary

Based on the implemented pipeline and its known outputs:

- **~3,000** unique finance tweets collected (no paid API).
- **~13,250** TF-IDF vocabulary terms built from the preprocessed token stream.
- **Finance-aware sentiment analysis completed** — every tweet has a
  finance/emoji-adjusted `sentiment_score`, a `sentiment_label`, an
  `engagement_weight`, and a `weighted_sentiment`.
- **Aggregation completed** across hour, hashtag, and cashtag dimensions.
- **95% bootstrap confidence intervals computed** for the mean weighted sentiment
  of every group.

No experimental claims are made beyond these implemented, verified outputs.
