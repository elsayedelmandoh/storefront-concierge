"""Arabic normalisation and tokenisation for the lexical half of the retriever."""
from __future__ import annotations

import re
import unicodedata

ARABIC_RANGE = re.compile(r"[\u0600-\u06FF]")
WORD_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3]+|[A-Za-z]+|[\d\u0660-\u0669]+")
AR_DIGITS = str.maketrans("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669", "0123456789")

_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = re.compile("\u0640")

CHAR_MAP = {
    "\u0623": "\u0627",  # alef with hamza -> alef
    "\u0625": "\u0627",
    "\u0622": "\u0627",
    "\u0671": "\u0627",
    "\u0649": "\u064A",  # alef maksura -> ya
    "\u0626": "\u064A",
    "\u0624": "\u0648",
    "\u0629": "\u0647",  # ta marbuta -> ha
}

# Words that carry no retrieval signal. Kept short on purpose: "بكام" (how
# much), "متى" and "هل" style intent words stay in, because the confidence
# score has to see them.
STOPWORDS = {
    "في", "من", "علي", "على", "عن", "الي", "هل", "ما", "ماذا", "هو", "هي",
    "انا", "انت", "احنا", "هم", "دي", "ده", "دا", "ذلك", "هذا", "هذه", "كل", "اي", "ايه",
    "لو", "او", "و", "ب", "ل", "ال", "مع", "بعد", "قبل",
    "بتاع", "بتاعت", "اللي", "التي", "الذي", "كمان", "برضو", "بس", "يعني",
}

LATIN_STOPWORDS = {
    "a", "an", "the", "is", "are", "of", "to", "in", "on", "for", "and", "or", "with",
}


def normalize_ar(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _TASHKEEL.sub("", text)
    text = _TATWEEL.sub("", text)
    return "".join(CHAR_MAP.get(ch, ch) for ch in text)


def _strip_prefixes(tok: str) -> str:
    """Peel conjunction and preposition prefixes so 'بالشحن' meets 'الشحن'."""
    if len(tok) > 5 and tok.startswith("لل"):
        return "ال" + tok[2:]
    if len(tok) > 4 and tok[0] in "وف":
        tok = tok[1:]
    if len(tok) > 5 and tok[0] in "بلك" and tok[1:3] == "ال":
        tok = tok[1:]
    return tok


def _article_forms(tok: str) -> list[str]:
    """Both article forms, so 'قاهره' and 'القاهره' meet in the index."""
    if tok.startswith("ال") and len(tok) > 4:
        return [tok, tok[2:]]
    if len(tok) > 3:
        return [tok, "ال" + tok]
    return [tok]


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for raw in WORD_RE.findall(normalize_ar(text)):
        tok = raw.translate(AR_DIGITS)
        if tok[0].isdigit():
            out.append(tok)
            continue
        if ARABIC_RANGE.match(tok[0]):
            tok = _strip_prefixes(tok)
            if tok in STOPWORDS or len(tok) < 2:
                continue
            out.extend(_article_forms(tok))
        else:
            tok = tok.lower()
            if len(tok) > 1 and tok not in LATIN_STOPWORDS:
                out.append(tok)
    return out
