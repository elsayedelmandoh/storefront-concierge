"""A numpy-only embedder, for hosts where torch is not available (Pyodide).

The transformer encoder cannot run in a browser: sentence-transformers needs
torch, and torch has no Pyodide wheel. This replaces the dense half with a
deterministic character n-gram vector space over the same normalised Arabic
tokens. Character n-grams suit Arabic well, because most of its morphology is
prefixes and suffixes on a stable root, and they also absorb spelling slips in
a way word-level matching cannot.

It exposes the same `encode` signature as SentenceTransformer so the retriever
does not care which one it is given.
"""
from __future__ import annotations

import zlib

import numpy as np

from .text import tokenize

DIM = 4096
NGRAM_SIZES = (3, 4, 5)


def _bucket(gram: str, dim: int) -> int:
    return zlib.crc32(gram.encode("utf-8")) % dim


class CharNgramEmbedder:
    def __init__(self, dim: int = DIM, ngram_sizes: tuple[int, ...] = NGRAM_SIZES):
        self.dim = dim
        self.ngram_sizes = ngram_sizes

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        if not tokens:
            return vec
        for tok in tokens:                       # word level, sublinear tf
            vec[_bucket("w:" + tok, self.dim)] += 1.0
        joined = " ".join(tokens)
        for n in self.ngram_sizes:               # character level
            for i in range(len(joined) - n + 1):
                gram = joined[i:i + n]
                if " " in gram:
                    continue
                vec[_bucket("c:" + gram, self.dim)] += 0.5
        np.log1p(vec, out=vec)
        return vec

    def encode(self, texts, normalize_embeddings=True, batch_size=16,
               show_progress_bar=False, convert_to_numpy=True, **kwargs):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        out = np.zeros((len(items), self.dim), dtype=np.float32)
        for i, text in enumerate(items):
            out[i] = self._vector(text)
        if normalize_embeddings:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = out / np.maximum(norms, 1e-8)
        return out[0] if single else out
