"""Entry point called from the page once Pyodide has the sources loaded."""
import json

from src.answer import answer_question
from src.corpus import load_docs
from src.guard import FAILED, clean_question, input_problem
from src.local_embedder import CharNgramEmbedder
from src.retrieval import HybridRetriever

# Calibrated on the dev split for this stack: see eval/calibrate_browser.py
DENSE_FLOOR = 0.25
DENSE_CEIL = 0.80
ABSTAIN = 0.32

RETRIEVER = HybridRetriever(
    load_docs("data"),
    embedder=CharNgramEmbedder(),
    dense_floor=DENSE_FLOOR,
    dense_ceil=DENSE_CEIL,
    abstain_threshold=ABSTAIN, unknown_term_weight=1.0,
)


def _sources(result):
    return [
        {"n": hit.rank, "doc_id": hit.doc.doc_id, "label": hit.doc.label(),
         "type": hit.doc.doc_type, "confidence": round(hit.confidence, 2)}
        for hit in result.hits[:5]
    ]


def ask(raw):
    """Return a JSON string: {text, sources, abstained, note}."""
    question = clean_question(raw)
    problem = input_problem(question)
    if problem:
        return json.dumps({"text": problem, "sources": [], "abstained": True, "note": ""},
                          ensure_ascii=False)
    try:
        result = answer_question(question, RETRIEVER)
    except Exception:
        return json.dumps({"text": FAILED, "sources": [], "abstained": True, "note": ""},
                          ensure_ascii=False)
    body, _, _ = result.text.partition("\n\n**المصادر**\n")
    note = "أعلى مستندات اتلقت، وكلها تحت حد الثقة" if result.abstained else ""
    return json.dumps({"text": body, "sources": _sources(result),
                       "abstained": result.abstained, "note": note}, ensure_ascii=False)
