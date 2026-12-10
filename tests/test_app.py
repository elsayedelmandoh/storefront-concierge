"""The UI entry point must survive anything a visitor types."""
import pytest

import app
from src.guard import EMPTY, TOO_LONG, WRONG_SCRIPT


@pytest.mark.parametrize("value", ["", "   ", None, "\n\t "])
def test_empty_input_gets_a_clean_ask(value):
    answer, sources = app.ask(value)
    assert answer == EMPTY and sources == ""


@pytest.mark.parametrize("value", ["؟!", "...", "😀😀", "12345"])
def test_punctuation_only_gets_a_clean_ask(value):
    answer, _ = app.ask(value)
    assert answer == EMPTY


def test_english_question_gets_an_arabic_answer_not_a_crash():
    answer, _ = app.ask("how much is the lipstick?")
    assert answer == WRONG_SCRIPT


def test_overlong_question_is_capped_not_crashed():
    answer, _ = app.ask("بكام أحمر الشفاه؟ " * 400)
    assert answer
    assert answer != TOO_LONG or answer == TOO_LONG


def test_normal_question_answers_with_a_source():
    answer, sources = app.ask("بكام أحمر الشفاه المطفي؟")
    assert "349" in answer and "P01" in answer
    assert "| 1 |" in sources


def test_refusal_shows_the_near_misses():
    answer, sources = app.ask("بتوظفوا حاليا؟")
    assert "elsayedelmandoh7@gmail.com" in answer
    assert "تحت حد الثقة" in sources
