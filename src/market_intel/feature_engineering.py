"""Stage 2 — feature engineering for the Market Intelligence Pipeline.

Builds a TF-IDF representation over the ``text_tfidf`` column produced in Stage 1
and derives:

* per-document scalar TF-IDF features, appended to ``data/features.parquet``
  (every existing column preserved);
* the top global TF-IDF terms and the top terms grouped by ``collected_query``,
  exported to ``reports/top_terms.csv``.

``text_tfidf`` is already tokenised/normalised in Stage 1, so the vectoriser
splits on whitespace (``tokenizer=str.split``, ``lowercase=False``) instead of
sklearn's default word pattern — which would strip the ``$`` from cashtags and
merge ``$reliance`` back into the plain word ``reliance``, undoing Stage 1.

No matrix / vectoriser artefacts are persisted (no joblib / npz / vocabulary
files) — only ``features.parquet`` and ``top_terms.csv``. This stage does not do
sentiment analysis or visualisation.
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

log = logging.getLogger("feature_engineering")

# --------------------------------------------------------------------------- #
# Paths / constants
# --------------------------------------------------------------------------- #

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "preprocessed.parquet"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "features.parquet"
DEFAULT_TOP_TERMS = PROJECT_ROOT / "reports" / "top_terms.csv"

GLOBAL_SCOPE = "__global__"
UNKNOWN_GROUP = "__unknown__"

NEW_COLUMNS: tuple[str, ...] = (
    "doc_length", "tfidf_nnz", "tfidf_sum", "tfidf_max", "tfidf_top_terms",
)


@dataclass
class FeatureConfig:
    """Knobs for a feature-engineering run. No global state."""

    input_path: Path = DEFAULT_INPUT
    output_path: Path = DEFAULT_OUTPUT
    top_terms_path: Path = DEFAULT_TOP_TERMS
    text_column: str = "text_tfidf"
    group_column: str = "collected_query"
    ngram_max: int = 1              # 1 = unigrams; >1 adds n-grams up to this size
    min_df: int = 1
    max_df: float = 1.0
    top_n: int = 25                 # top terms per scope in the CSV
    per_doc_top_k: int = 5          # top terms stored per document
    log_level: str = "INFO"


@dataclass
class FeatureResult:
    """Outputs of a run held in memory (the unit-test seam)."""

    features: pl.DataFrame
    top_terms: pl.DataFrame
    vocabulary_size: int
    avg_doc_length: float
    n_docs: int


class FeatureEngineer:
    """Fits TF-IDF and derives document- and corpus-level features."""

    def __init__(self, cfg: FeatureConfig):
        self.cfg = cfg

    # -- vectoriser ------------------------------------------------------- #

    def build_vectorizer(self) -> TfidfVectorizer:
        """Whitespace tokeniser over already-normalised Stage 1 tokens."""
        return TfidfVectorizer(
            tokenizer=str.split,      # tokens are pre-split; preserves $cashtags
            token_pattern=None,       # silence the "unused" warning
            lowercase=False,          # Stage 1 already lowercased the token path
            ngram_range=(1, self.cfg.ngram_max),
            min_df=self.cfg.min_df,
            max_df=self.cfg.max_df,
        )

    # -- ranking helper --------------------------------------------------- #

    def _rank_terms(self, matrix: csr_matrix, vocab: np.ndarray, scope: str) -> list[dict]:
        """Top-N terms in a (sub)matrix by summed TF-IDF weight, with doc freq."""
        scores = np.asarray(matrix.sum(axis=0)).ravel()
        doc_freq = matrix.getnnz(axis=0)
        rows: list[dict] = []
        for rank, j in enumerate(np.argsort(scores)[::-1], start=1):
            score = float(scores[j])
            if score <= 0.0:          # no more terms present in this scope
                break
            rows.append({
                "scope": scope,
                "rank": rank,
                "term": str(vocab[j]),
                "score": round(score, 6),
                "doc_freq": int(doc_freq[j]),
            })
            if rank >= self.cfg.top_n:
                break
        return rows

    def global_top_terms(self, matrix: csr_matrix, vocab: np.ndarray) -> list[dict]:
        """Highest-weighted terms across the whole corpus."""
        return self._rank_terms(matrix, vocab, GLOBAL_SCOPE)

    def grouped_top_terms(self, matrix: csr_matrix, vocab: np.ndarray,
                          groups: list[str]) -> list[dict]:
        """Highest-weighted terms within each collected_query group."""
        index: dict[str, list[int]] = {}
        for i, g in enumerate(groups):
            key = g if g not in (None, "") else UNKNOWN_GROUP
            index.setdefault(str(key), []).append(i)
        rows: list[dict] = []
        for key in sorted(index):
            rows.extend(self._rank_terms(matrix[index[key]], vocab, key))
        return rows

    # -- per-document features -------------------------------------------- #

    @staticmethod
    def _per_doc_top_terms(matrix: csr_matrix, vocab: np.ndarray, k: int) -> list[list[str]]:
        """Top-k highest-weighted terms for each document (row)."""
        out: list[list[str]] = []
        indptr, indices, data = matrix.indptr, matrix.indices, matrix.data
        for i in range(matrix.shape[0]):
            lo, hi = indptr[i], indptr[i + 1]
            if lo == hi:
                out.append([])
                continue
            row_idx, row_val = indices[lo:hi], data[lo:hi]
            if row_val.size > k:
                sel = np.argpartition(row_val, -k)[-k:]
                sel = sel[np.argsort(row_val[sel])[::-1]]
            else:
                sel = np.argsort(row_val)[::-1]
            out.append([str(vocab[row_idx[j]]) for j in sel])
        return out

    def _append_features(self, df: pl.DataFrame, matrix: csr_matrix,
                         vocab: np.ndarray, doc_length: list[int]) -> pl.DataFrame:
        """Append the per-document TF-IDF feature columns to the frame."""
        nnz = matrix.getnnz(axis=1)
        tfidf_sum = np.asarray(matrix.sum(axis=1)).ravel()
        if matrix.shape[1] > 0:
            tfidf_max = matrix.max(axis=1).toarray().ravel()
        else:
            tfidf_max = np.zeros(matrix.shape[0])
        top_terms = self._per_doc_top_terms(matrix, vocab, self.cfg.per_doc_top_k)

        return df.with_columns([
            pl.Series("doc_length", doc_length, dtype=pl.Int64),
            pl.Series("tfidf_nnz", nnz.tolist(), dtype=pl.Int64),
            pl.Series("tfidf_sum", tfidf_sum.tolist(), dtype=pl.Float64),
            pl.Series("tfidf_max", tfidf_max.tolist(), dtype=pl.Float64),
            pl.Series("tfidf_top_terms", top_terms, dtype=pl.List(pl.Utf8)),
        ])

    # -- orchestration ---------------------------------------------------- #

    def run_frame(self, df: pl.DataFrame) -> FeatureResult:
        """Compute all features for an in-memory frame (no file I/O)."""
        if self.cfg.text_column not in df.columns:
            raise KeyError(f"text column '{self.cfg.text_column}' not in dataset")
        collisions = [c for c in NEW_COLUMNS if c in df.columns]
        if collisions:
            raise ValueError(f"feature columns already present: {collisions}")

        texts = [t if isinstance(t, str) else "" for t in df[self.cfg.text_column].to_list()]
        if not any(texts):
            raise ValueError(f"no non-empty '{self.cfg.text_column}' documents to vectorise")

        vectorizer = self.build_vectorizer()
        matrix = vectorizer.fit_transform(texts).tocsr()
        vocab = vectorizer.get_feature_names_out()

        doc_length = [len(t.split()) for t in texts]
        avg_len = round(sum(doc_length) / len(doc_length), 4)

        features = self._append_features(df, matrix, vocab, doc_length)

        groups = df[self.cfg.group_column].to_list() if self.cfg.group_column in df.columns else []
        rows = self.global_top_terms(matrix, vocab)
        if groups:
            rows.extend(self.grouped_top_terms(matrix, vocab, groups))
        top_terms = pl.DataFrame(
            rows,
            schema={"scope": pl.Utf8, "rank": pl.Int64, "term": pl.Utf8,
                    "score": pl.Float64, "doc_freq": pl.Int64},
        )

        log.info("vocabulary_size=%d | avg_doc_length=%.2f | n_docs=%d",
                 len(vocab), avg_len, len(texts))
        return FeatureResult(features, top_terms, len(vocab), avg_len, len(texts))

    def run(self) -> FeatureResult:
        """Read input parquet, compute features, write parquet + CSV outputs."""
        log.info("reading %s", self.cfg.input_path)
        df = pl.read_parquet(self.cfg.input_path)
        log.info("loaded %d rows", df.height)

        result = self.run_frame(df)

        self.cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
        result.features.write_parquet(self.cfg.output_path, compression="zstd")
        log.info("wrote %s (%d columns)", self.cfg.output_path, len(result.features.columns))

        self.cfg.top_terms_path.parent.mkdir(parents=True, exist_ok=True)
        result.top_terms.write_csv(self.cfg.top_terms_path)
        log.info("wrote %s (%d rows)", self.cfg.top_terms_path, result.top_terms.height)
        return result


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def engineer_features(input_path: Path = DEFAULT_INPUT,
                      output_path: Path = DEFAULT_OUTPUT,
                      top_terms_path: Path = DEFAULT_TOP_TERMS,
                      cfg: FeatureConfig | None = None) -> FeatureResult:
    """Run Stage 2 end-to-end and write the outputs."""
    cfg = cfg or FeatureConfig()
    cfg.input_path = Path(input_path)
    cfg.output_path = Path(output_path)
    cfg.top_terms_path = Path(top_terms_path)
    return FeatureEngineer(cfg).run()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2 — TF-IDF feature engineering.")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--top-terms", type=Path, default=DEFAULT_TOP_TERMS)
    p.add_argument("--text-column", default="text_tfidf")
    p.add_argument("--group-column", default="collected_query")
    p.add_argument("--ngram-max", type=int, default=1, help="max n-gram size (1 = unigrams)")
    p.add_argument("--min-df", type=int, default=1)
    p.add_argument("--max-df", type=float, default=1.0)
    p.add_argument("--top-n", type=int, default=25, help="top terms per scope in the CSV")
    p.add_argument("--per-doc-top-k", type=int, default=5)
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )
    cfg = FeatureConfig(
        input_path=args.input,
        output_path=args.output,
        top_terms_path=args.top_terms,
        text_column=args.text_column,
        group_column=args.group_column,
        ngram_max=args.ngram_max,
        min_df=args.min_df,
        max_df=args.max_df,
        top_n=args.top_n,
        per_doc_top_k=args.per_doc_top_k,
        log_level=args.log_level,
    )
    if not cfg.input_path.exists():
        log.error("input parquet not found: %s", cfg.input_path)
        return 2
    try:
        FeatureEngineer(cfg).run()
    except Exception:  # noqa: BLE001
        log.exception("feature engineering failed")
        return 1
    print(f"features -> {cfg.output_path} | top terms -> {cfg.top_terms_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
