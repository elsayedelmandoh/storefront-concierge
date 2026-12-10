"""BM25 with no third-party dependency, for the in-browser build.

Mirrors rank_bm25.BM25Okapi (k1=1.5, b=0.75, the same idf and the same
negative-idf epsilon rule) so the two entry points score documents identically.
tests/test_bm25_lite.py checks that equivalence against rank_bm25.
"""
from __future__ import annotations

import math

import numpy as np


class BM25Lite:
    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75,
                 epsilon: float = 0.25):
        self.k1, self.b, self.epsilon = k1, b, epsilon
        self.corpus_size = len(corpus_tokens)
        self.doc_len = np.array([len(doc) for doc in corpus_tokens], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if self.corpus_size else 0.0
        self.doc_freqs: list[dict[str, int]] = []
        nd: dict[str, int] = {}                      # document frequency, not term frequency
        for doc in corpus_tokens:
            freq: dict[str, int] = {}
            for tok in doc:
                freq[tok] = freq.get(tok, 0) + 1
            for tok in freq:
                nd[tok] = nd.get(tok, 0) + 1
            self.doc_freqs.append(freq)
        self.idf: dict[str, float] = {}
        for tok, df in nd.items():
            self.idf[tok] = math.log(self.corpus_size - df + 0.5) - math.log(df + 0.5)
        average_idf = sum(self.idf.values()) / len(self.idf) if self.idf else 0.0
        floor = self.epsilon * average_idf
        for tok, value in self.idf.items():
            if value < 0:
                self.idf[tok] = floor

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=float)
        if not query_tokens or not self.corpus_size:
            return scores
        for tok in query_tokens:
            q_freq = query_tokens.count(tok)
            idf = self.idf.get(tok, 0.0)
            if idf == 0.0:
                continue
            for i, freq in enumerate(self.doc_freqs):
                tf = freq.get(tok)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / (self.avgdl or 1.0))
                scores[i] += idf * (tf * (self.k1 + 1) / denom) * q_freq
        return scores
