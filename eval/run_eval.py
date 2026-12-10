"""Evaluate retrieval and the abstain gate on the labelled question set.

Usage:
    python -m eval.run_eval --split test
    python -m eval.run_eval --split all --show-errors
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.corpus import load_docs  # noqa: E402
from src.retrieval import HybridRetriever  # noqa: E402

QUESTIONS = ROOT / "eval" / "questions.jsonl"


def load_questions(split: str = "all") -> list[dict]:
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows if split == "all" else [r for r in rows if r["split"] == split]


def evaluate(retriever: HybridRetriever, questions: list[dict], k: int = 5, threshold: float | None = None) -> dict:
    tau = retriever.abstain_threshold if threshold is None else threshold
    per_question = []
    for q in questions:
        hits = retriever.search(q["question"], k=k)
        ids = [h.doc.doc_id for h in hits]
        conf = hits[0].confidence if hits else 0.0
        abstained = conf < tau
        rank = next((i + 1 for i, doc_id in enumerate(ids) if doc_id in q["gold"]), None)
        per_question.append({
            "id": q["id"], "question": q["question"], "answerable": q["answerable"],
            "gold": q["gold"], "top5": ids, "rank": rank, "confidence": round(conf, 4),
            "abstained": abstained,
        })

    ans = [r for r in per_question if r["answerable"]]
    un = [r for r in per_question if not r["answerable"]]
    metrics = {
        "split_size": len(per_question),
        "answerable": len(ans),
        "unanswerable": len(un),
        "recall_at_5": round(sum(1 for r in ans if r["rank"]) / len(ans), 3) if ans else None,
        "mrr": round(sum(1.0 / r["rank"] for r in ans if r["rank"]) / len(ans), 3) if ans else None,
        "answered_when_answerable": round(sum(1 for r in ans if not r["abstained"]) / len(ans), 3) if ans else None,
        "abstention_on_out_of_scope": round(sum(1 for r in un if r["abstained"]) / len(un), 3) if un else None,
        "threshold": tau,
    }
    return {"metrics": metrics, "per_question": per_question}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["dev", "test", "all"])
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--show-errors", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    retriever = HybridRetriever(load_docs(ROOT / "data"))
    result = evaluate(retriever, load_questions(args.split), threshold=args.threshold)

    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    if args.show_errors:
        for r in result["per_question"]:
            wrong = (r["answerable"] and not r["rank"]) or (r["answerable"] and r["abstained"]) \
                or (not r["answerable"] and not r["abstained"])
            if wrong:
                print(f"  [{r['id']}] conf={r['confidence']:.3f} abstained={r['abstained']} "
                      f"rank={r['rank']} top5={r['top5']} :: {r['question']}")
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
