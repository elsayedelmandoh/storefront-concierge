"""The dependency-free BM25 must score exactly like rank_bm25."""
import numpy as np
from rank_bm25 import BM25Okapi

from src.bm25_lite import BM25Lite
from src.corpus import load_docs
from src.text import tokenize


def test_scores_match_rank_bm25():
    docs = load_docs("data")
    tokens = [tokenize(d.index_text) for d in docs]
    reference = BM25Okapi(tokens)
    lite = BM25Lite(tokens)
    for query in ["بكام أحمر الشفاه المطفي؟", "الشحن بكام للقاهرة؟", "حالة طلب SMP-10577 إيه؟",
                  "أقدر أرجّع ماسكارا مفتوحة؟", "سيروم فيتامين سي"]:
        q = tokenize(query)
        a = np.asarray(reference.get_scores(q))
        b = np.asarray(lite.get_scores(q))
        assert np.allclose(a, b, atol=1e-9), query


def test_idf_matches_rank_bm25():
    docs = load_docs("data")
    tokens = [tokenize(d.index_text) for d in docs]
    reference = BM25Okapi(tokens)
    lite = BM25Lite(tokens)
    for tok, value in reference.idf.items():
        assert abs(value - lite.idf[tok]) < 1e-9, tok
