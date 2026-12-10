"""One process: calibrate the abstain threshold on dev, then report dev/test/all.

Writes eval/results.json and prints the markdown tables used in the README.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run_eval import evaluate, load_questions  # noqa: E402
from src.corpus import load_docs  # noqa: E402
from src.retrieval import HybridRetriever  # noqa: E402


def calibrate(retriever, dev):
    rows = []
    for i in range(30, 91):
        tau = i / 100
        m = evaluate(retriever, dev, threshold=tau)["metrics"]
        balanced = 0.5 * (m["answered_when_answerable"] + m["abstention_on_out_of_scope"])
        rows.append((round(balanced, 4), tau))
    rows.sort(key=lambda r: (-r[0], r[1]))
    best = rows[0][0]
    plateau = sorted(t for s, t in rows if s == best)
    start = plateau[0]
    for a, b in zip(plateau, plateau[1:]):
        if round(b - a, 4) > 0.011:
            start = b
    end = max(t for t in plateau if t >= start)
    return round((start + end) / 2, 2), best, (start, end)


def main() -> None:
    retriever = HybridRetriever(load_docs(ROOT / "data"))
    dev, test = load_questions("dev"), load_questions("test")
    tau, best, plateau = calibrate(retriever, dev)
    print(f"dev plateau {plateau[0]:.2f}-{plateau[1]:.2f}, balanced accuracy {best:.3f} -> threshold {tau:.2f}\n")

    out = {"threshold": tau, "dev_plateau": list(plateau), "dev_balanced_accuracy": best}
    for split, qs in (("dev", dev), ("test", test), ("all", dev + test)):
        res = evaluate(retriever, qs, threshold=tau)
        out[split] = res
        m = res["metrics"]
        print(f"{split}: n={m['split_size']} answerable={m['answerable']} out_of_scope={m['unanswerable']} "
              f"Recall@5={m['recall_at_5']} MRR={m['mrr']} "
              f"answered_when_answerable={m['answered_when_answerable']} "
              f"abstention_on_out_of_scope={m['abstention_on_out_of_scope']}")

    print("\nmarkdown rows (test split):")
    print("| # | Question | Expected | Top hit | Rank | Confidence | Behaviour |")
    print("|---|----------|----------|---------|------|------------|-----------|")
    for r in out["test"]["per_question"]:
        expected = "answer from " + ", ".join(r["gold"]) if r["gold"] else "refuse"
        if r["abstained"]:
            behaviour = "refused"
        else:
            behaviour = "answered"
        print(f"| {r['id'][1:]} | {r['question']} | {expected} | {r['top5'][0]} | "
              f"{r['rank'] or '-'} | {r['confidence']:.2f} | {behaviour} |")

    Path(ROOT / "eval" / "results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nwrote eval/results.json")


if __name__ == "__main__":
    main()
