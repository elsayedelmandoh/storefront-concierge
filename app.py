"""Storefront Concierge — an Arabic product-enquiry assistant for an online store.

Grounded on the store's own catalog and policies. Every answer carries the
source it came from, and questions the corpus cannot answer are refused
instead of guessed.
"""
from __future__ import annotations

import logging
import os

import gradio as gr

from src.answer import answer_question
from src.corpus import load_docs
from src.guard import FAILED, clean_question, input_problem
from src.retrieval import HybridRetriever

logging.basicConfig(level=logging.INFO)

RETRIEVER = HybridRetriever(load_docs("data"))

CSS = """
.gradio-container { font-family: 'Segoe UI', Tahoma, sans-serif; }
#answer, #answer * { direction: rtl; text-align: right; line-height: 1.9; }
.rtl { direction: rtl; text-align: right; }
footer { display: none !important; }
"""

EXAMPLES = [
    "بكام أحمر الشفاه المطفي؟",
    "الشحن بكام لأسوان؟",
    "أقدر أرجّع ماسكارا مفتوحة؟",
    "حالة طلب SMP-10577 إيه؟",
    "بتقبلوا دفع بالكارت؟",
    "بتوظفوا حاليا؟",
]


def ask(question: str) -> tuple[str, str]:
    cleaned = clean_question(question)
    problem = input_problem(cleaned)
    if problem:
        return problem, ""
    try:
        result = answer_question(cleaned, RETRIEVER)
    except Exception:                      # never show a stack trace to a customer
        logging.exception("answer failed")
        return FAILED, ""
    rows = ["| # | المستند | النوع | درجة الثقة |", "|---|---|---|---|"]
    for hit in result.hits[:5]:
        rows.append(f"| {hit.rank} | {hit.doc.doc_id} — {hit.doc.title} | {hit.doc.doc_type} "
                    f"| {hit.confidence:.2f} |")
    sources = "\n".join(rows)
    if result.abstained:
        sources = f"أعلى مستندات اتلقت (كلها تحت حد الثقة):\n\n{sources}"
    return result.text, sources


with gr.Blocks(css=CSS, title="مساعد المتجر") as demo:
    gr.Markdown(
        "# مساعد المتجر\n"
        "اسأل عن أي منتج أو سعر أو مقاس أو شحن أو استرجاع أو حالة طلب. "
        "المساعد بيجاوب من كتالوج المتجر وسياساته بس، وبيوضح المصدر تحت كل رد. "
        "لو الإجابة مش موجودة في الكتالوج، بيقول كده ومش بيخمّن.\n\n"
        "> الكتالوج والسياسات اللي هنا **عينة تجريبية اصطناعية**. مفيش علامة تجارية حقيقية، "
        "ولا منتج حقيقي، ولا بيانات عميل."
    )
    with gr.Row():
        with gr.Column(scale=3):
            question = gr.Textbox(label="سؤالك", placeholder="مثال: الشحن بكام للقاهرة؟", lines=2)
            with gr.Row():
                submit = gr.Button("اسأل", variant="primary")
                clear = gr.Button("مسح")
        with gr.Column(scale=2):
            gr.Examples(examples=EXAMPLES, inputs=question, label="أسئلة جاهزة")
    answer = gr.Markdown(label="الرد", elem_id="answer")
    with gr.Accordion("المصادر اللي استخدمها المساعد", open=False):
        sources = gr.Markdown(elem_classes="rtl")

    submit.click(ask, inputs=question, outputs=[answer, sources])
    question.submit(ask, inputs=question, outputs=[answer, sources])
    clear.click(lambda: ("", "", ""), outputs=[question, answer, sources])

if __name__ == "__main__":
    demo.launch(server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
                server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")))
