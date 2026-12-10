import pytest

from src.answer import ABSTAIN, answer_question
from src.corpus import load_docs
from src.retrieval import HybridRetriever


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever(load_docs("data"))


def test_answer_carries_a_citation(retriever):
    a = answer_question("بكام أحمر الشفاه المطفي؟", retriever)
    assert not a.abstained
    assert "[1]" in a.text and "المصادر" in a.text
    assert a.sources[0]["doc_id"] == "P01"


def test_answer_quotes_the_price_from_the_catalog(retriever):
    a = answer_question("بكام أحمر الشفاه المطفي؟", retriever)
    assert "349" in a.text


def test_order_answer_states_the_status(retriever):
    a = answer_question("حالة طلب SMP-10577 إيه؟", retriever)
    assert "خارج للتوصيل" in a.text and "SMP-10577" in a.text


def test_out_of_scope_returns_the_support_line(retriever):
    a = answer_question("بتوظفوا حاليا؟", retriever)
    assert a.abstained
    assert a.text == ABSTAIN
    assert "elsayedelmandoh7@gmail.com" in a.text


def test_abstain_line_never_contains_a_price(retriever):
    a = answer_question("عندكم عدسات لاصقة؟", retriever)
    assert a.abstained and "جنيه" not in a.text
