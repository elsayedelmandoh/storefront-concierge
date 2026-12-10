"""Input handling: keep the assistant answerable no matter what arrives."""
from __future__ import annotations

import re

MAX_QUESTION_CHARS = 400

ARABIC_LETTER = re.compile(r"[\u0621-\u064A]")
LATIN_LETTER = re.compile(r"[A-Za-z]")

EMPTY = "اكتب سؤالك الأول، وأنا أجاوب من كتالوج المتجر وسياساته."
WRONG_SCRIPT = ("المساعد ده بيجاوب بالعربي بس. اكتب سؤالك بالعربي وأنا أجاوبك "
                "من كتالوج المتجر وسياساته.")
TOO_LONG = "سؤالك طويل أوي. اختصره في سطر أو سطرين وأنا أجاوبك."
FAILED = "حصلت مشكلة مؤقتة وأنا بجاوب. جرّب تاني، أو اكتب لنا على elsayedelmandoh7@gmail.com."


def clean_question(raw: str | None) -> str:
    """Trim, collapse whitespace and cap the length. Returns '' when unusable."""
    if not raw:
        return ""
    text = re.sub(r"\s+", " ", str(raw)).strip()
    return text[:MAX_QUESTION_CHARS]


def input_problem(question: str) -> str | None:
    """A message to return instead of answering, or None when the input is usable."""
    if not question:
        return EMPTY
    has_arabic = bool(ARABIC_LETTER.search(question))
    has_latin = bool(LATIN_LETTER.search(question))
    if not has_arabic and has_latin:
        return WRONG_SCRIPT
    if not has_arabic and not has_latin:
        # punctuation, emoji or digits only: nothing to search for
        return EMPTY
    return None
