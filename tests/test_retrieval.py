import pytest

from src.corpus import load_docs
from src.retrieval import HybridRetriever


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever(load_docs("data"))


def test_indexes_every_document(retriever):
    assert len(retriever.docs) == 60


def test_product_question_finds_the_product(retriever):
    hits = retriever.search("بكام أحمر الشفاه المطفي؟", k=5)
    assert hits[0].doc.doc_id == "P01"


def test_order_number_finds_that_order(retriever):
    hits = retriever.search("حالة طلب SMP-10577 إيه؟", k=5)
    assert hits[0].doc.doc_id == "SMP-10577"


def test_policy_question_finds_the_policy(retriever):
    hits = retriever.search("الشحن مجاني من كام جنيه؟", k=5)
    assert hits[0].doc.doc_id == "SHIP-02"


def test_out_of_scope_question_abstains(retriever):
    assert retriever.should_abstain("بتوظفوا حاليا؟") is True
    assert retriever.should_abstain("عندكم جفت كارد؟") is True


def test_answerable_question_does_not_abstain(retriever):
    assert retriever.should_abstain("بكام أحمر الشفاه المطفي؟") is False


def test_confidence_is_bounded(retriever):
    for q in ("بكام أحمر الشفاه المطفي؟", "عندكم جفت كارد؟", "؟"):
        hits = retriever.search(q, k=3)
        assert hits
        for hit in hits:
            assert 0.0 <= hit.confidence <= 1.0


def test_results_are_ordered_by_confidence(retriever):
    hits = retriever.search("الشحن بكام للقاهرة؟", k=5)
    scores = [h.confidence for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_unknown_word_only_query_abstains(retriever):
    assert retriever.should_abstain("زززززززززززز") is True
