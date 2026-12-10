"""Pick the abstain threshold on the dev split only.

The objective is balanced accuracy: the mean of the share of answerable
questions that still get an answer and the share of out-of-scope questions
that are correctly refused. The test split is never used here.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run_eval import evaluate, load_questions  # noqa: E402
from src.corpus import load_docs  # noqa: E402
from src.retrieval import HybridRetriever  # noqa: E402


def main() -> None:
    retriever = HybridRetriever(load_docs(ROOT / "data"))
    dev = load_questions("dev")
    rows = []
    for i in range(30, 91):
        tau = i / 100
        m = evaluate(retriever, dev, threshold=tau)["metrics"]
        if m["answered_when_answerable"] is None or m["abstention_on_out_of_scope"] is None:
            continue
        balanced = 0.5 * (m["answered_when_answerable"] + m["abstention_on_out_of_scope"])
        rows.append((round(balanced, 4), tau, m["answered_when_answerable"], m["abstention_on_out_of_scope"]))
    rows.sort(key=lambda r: (-r[0], r[1]))
    print("best balanced accuracy on dev:")
    for r in rows[:8]:
        print(f"  balanced={r[0]:.3f} tau={r[1]:.2f} answered={r[2]:.3f} abstained={r[3]:.3f}")

    # Take the middle of the best plateau rather than its edge, so the chosen
    # threshold is not sitting on the cliff between two questions.
    best_score = rows[0][0]
    plateau = sorted(r[1] for r in rows if r[0] == best_score)
    start = plateau[0]
    for a, b in zip(plateau, plateau[1:]):
        if round(b - a, 4) > 0.011:
            start = b
    end = start
    for t in plateau:
        if t >= start:
            end = t
    chosen = round((start + end) / 2, 2)
    print(f"\nplateau {start:.2f}-{end:.2f} at balanced accuracy {best_score:.3f}")
    print(f"chosen threshold: {chosen:.2f} (midpoint, {len(dev)} dev questions)")


if __name__ == "__main__":
    main()
