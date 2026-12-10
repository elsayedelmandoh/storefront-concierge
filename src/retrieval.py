"""Hybrid retrieval: BM25 fused with small dense embeddings.

Ranking: Reciprocal Rank Fusion (RRF) proposes a candidate pool, then an
absolute confidence score decides the final order, so ranking and the abstain
gate speak the same language:

    confidence = 0.5 * idf_weighted_coverage + 0.5 * dense_relative

`coverage` is the share of the query's idf mass that the document contains.
`dense_relative` rescales cosine similarity between `dense_floor` and
`dense_ceil` so the dense signal spans the same 0..1 range. The dense range and
the abstain threshold are calibrated on the dev split of the evaluation set
(see eval/calibrate.py); the test split is reported untouched.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
try:                                            # the browser build has no rank_bm25
    from rank_bm25 import BM25Okapi as _BM25
except ImportError:                             # pragma: no cover - Pyodide path
    from .bm25_lite import BM25Lite as _BM25

from .corpus import Doc
from .text import tokenize

DEFAULT_MODEL = "intfloat/multilingual-e5-small"
# e5 models expect an asymmetric prefix: "query: " on questions, "passage: " on documents.
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "
RRF_K = 60
DEFAULT_FLOOR = 0.55
DEFAULT_CEIL = 0.85
ABSTAIN_THRESHOLD = 0.80   # calibrated on the dev split, see eval/calibrate.py
DIGIT_TOKEN_WEIGHT = 3.0   # identifiers such as order numbers are highly specific
UNKNOWN_TERM_WEIGHT = 0.4  # an unseen word is usually intent, not content


@dataclass
class Hit:
    doc: Doc
    rank: int
    rrf: float
    bm25: float
    cosine: float
    coverage: float
    confidence: float


class HybridRetriever:
    def __init__(
        self,
        docs: list[Doc],
        model_name: str = DEFAULT_MODEL,
        dense_floor: float = DEFAULT_FLOOR,
        dense_ceil: float = DEFAULT_CEIL,
        abstain_threshold: float = ABSTAIN_THRESHOLD,
        embedder=None,
        unknown_term_weight: float = UNKNOWN_TERM_WEIGHT,
    ):
        if not docs:
            raise ValueError("no documents to index")
        self.docs = docs
        self.dense_floor = dense_floor
        self.dense_ceil = dense_ceil
        self.abstain_threshold = abstain_threshold
        self.unknown_term_weight = unknown_term_weight

        self.doc_tokens = [tokenize(d.index_text) for d in docs]
        self.doc_token_sets = [set(t) for t in self.doc_tokens]
        self.bm25 = _BM25(self.doc_tokens)
        self.idf = self.bm25.idf

        self.embedder = embedder or self._load_embedder(model_name)
        self.doc_embeddings = self.embedder.encode(
            [PASSAGE_PREFIX + d.index_text for d in docs],
            normalize_embeddings=True,
            batch_size=16,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    @staticmethod
    def _load_embedder(model_name: str):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name)

    # ---- scoring helpers -------------------------------------------------
    def _query_idf(self, tokens: list[str]) -> dict[str, float]:
        """idf per query term.

        A term the corpus has never seen is weighted at a fraction of the mean
        idf of the query's known terms: one unknown word should not sink an
        otherwise well covered question, while a query made entirely of unknown
        words still ends up with zero coverage.
        """
        unique = list(dict.fromkeys(tokens))
        known = [t for t in unique if t in self.idf]
        mean_known = float(np.mean([self.idf[t] for t in known])) if known else 1.0
        out = {}
        for t in unique:
            w = float(self.idf.get(t, self.unknown_term_weight * mean_known))
            if any(ch.isdigit() for ch in t):
                w *= DIGIT_TOKEN_WEIGHT
            out[t] = w
        return out

    def _coverage(self, token_set: set[str], qidf: dict[str, float]) -> float:
        total = sum(qidf.values())
        if total <= 0:
            return 0.0
        return sum(w for t, w in qidf.items() if t in token_set) / total

    def _dense_relative(self, cosine: float) -> float:
        span = self.dense_ceil - self.dense_floor
        if span <= 0:
            return 0.0
        return float(np.clip((cosine - self.dense_floor) / span, 0.0, 1.0))

    # ---- main ------------------------------------------------------------
    def search(self, query: str, k: int = 5) -> list[Hit]:
        q_tokens = tokenize(query)
        qidf = self._query_idf(q_tokens)

        if q_tokens:
            bm25_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=float)
        else:
            bm25_scores = np.zeros(len(self.docs))
        q_emb = self.embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True,
                                     show_progress_bar=False, convert_to_numpy=True)[0]
        cosines = np.asarray(self.doc_embeddings @ q_emb, dtype=float)

        rrf = np.zeros(len(self.docs))
        for order in (np.argsort(-bm25_scores, kind="stable"), np.argsort(-cosines, kind="stable")):
            for rank, idx in enumerate(order):
                rrf[idx] += 1.0 / (RRF_K + rank + 1)

        pool = np.argsort(-rrf, kind="stable")[: max(4 * k, 20)]
        scored: list[Hit] = []
        for idx in pool:
            cov = self._coverage(self.doc_token_sets[idx], qidf)
            conf = 0.5 * cov + 0.5 * self._dense_relative(float(cosines[idx]))
            scored.append(
                Hit(doc=self.docs[idx], rank=0, rrf=float(rrf[idx]),
                    bm25=float(bm25_scores[idx]), cosine=float(cosines[idx]),
                    coverage=float(cov), confidence=float(conf))
            )
        scored.sort(key=lambda h: (-h.confidence, h.doc.doc_id))
        for i, h in enumerate(scored):
            h.rank = i + 1
        return scored[:k]

    def confidence(self, query: str) -> tuple[float, Hit | None]:
        hits = self.search(query, k=1)
        return (hits[0].confidence, hits[0]) if hits else (0.0, None)

    def should_abstain(self, query: str) -> bool:
        return self.confidence(query)[0] < self.abstain_threshold
