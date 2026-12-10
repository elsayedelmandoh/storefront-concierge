"""Compose a grounded Arabic answer with a numbered citation, or abstain.

The answer is extractive on purpose: every sentence comes from one retrieved
document, so the assistant cannot invent a price, a fee or a policy. When the
best document is below the confidence threshold it says the answer is not in
the catalog instead of guessing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .corpus import STOCK_LABEL, Doc
from .retrieval import Hit, HybridRetriever

SUPPORT_EMAIL = "elsayedelmandoh7@gmail.com"

ABSTAIN = f"مالقيتش الإجابة دي في الكتالوج ولا في سياسات المتجر. اكتب لنا على {SUPPORT_EMAIL} ونرد عليك."


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    confidence: float
    sources: list[dict] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)


def _stock(p: dict) -> str:
    base = STOCK_LABEL[p["stock"]]
    if p["stock"] == "low_stock" and p.get("stock_qty"):
        return f"{base} (فاضل {p['stock_qty']} قطع)"
    return base


def render_doc(doc: Doc) -> str:
    if doc.doc_type == "product":
        p = doc.meta
        return (f"**{p['name']}** — {p['price_egp']} جنيه. {_stock(p)}. "
                f"الدرجات والمقاسات: {'، '.join(p['variants'])}. {p['description']}")
    if doc.doc_type == "order":
        o = doc.meta
        return (f"**الطلب {o['id']}** — {o['status']}. تم الطلب {o['placed']}، "
                f"التسليم: {o['delivered'] or 'لم يتم التسليم بعد'}. المنطقة: {o['zone']}. "
                f"الإجمالي {o['total_egp']} جنيه شامل {o['shipping_egp']} جنيه شحن. "
                f"المنتجات: {'، '.join(o['items'])}. {o['note']}")
    return f"**{doc.title}** — {doc.text}"


def answer_question(question: str, retriever: HybridRetriever, k: int = 5,
                    threshold: float | None = None) -> Answer:
    tau = retriever.abstain_threshold if threshold is None else threshold
    hits = retriever.search(question, k=k)
    if not hits or hits[0].confidence < tau:
        return Answer(question=question, text=ABSTAIN, abstained=True,
                      confidence=hits[0].confidence if hits else 0.0, hits=hits)

    top = hits[0]
    source = {"n": 1, "doc_id": top.doc.doc_id, "label": top.doc.label(),
              "confidence": round(top.confidence, 3)}
    text = f"{render_doc(top.doc)} [1]\n\n**المصادر**\n[1] {source['label']}"
    return Answer(question=question, text=text, abstained=False,
                  confidence=top.confidence, sources=[source], hits=hits)
