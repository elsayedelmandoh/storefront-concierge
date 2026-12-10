"""Calibrate the browser stack (numpy char n-gram dense half) on the dev split.

Two things are chosen here and nothing else:
  * the cosine rescale window (dense_floor, dense_ceil), because the char n-gram
    cosine lives in a different range from the transformer cosine;
  * the abstain threshold.
Objective, as the brief asks: refuse as much out-of-scope as possible without
answering materially fewer answerable questions than the torch build. A config
is admissible when it answers at least 7 of the 8 answerable dev questions;
among admissible configs we take the highest out-of-scope refusal, then MRR.
The test split is printed for information and never used to choose.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run_eval import evaluate, load_questions  # noqa: E402
from src.corpus import load_docs  # noqa: E402
from src.local_embedder import CharNgramEmbedder  # noqa: E402
from src.retrieval import HybridRetriever  # noqa: E402

MIN_ANSWERED_DEV = 0.875


def main() -> None:
    docs = load_docs(ROOT / "data")
    embedder = CharNgramEmbedder()
    dev, test = load_questions("dev"), load_questions("test")
    results = []

    for floor, ceil in itertools.product((0.20, 0.25, 0.30, 0.35, 0.40),
                                         (0.60, 0.70, 0.80, 0.85, 0.90)):
        if ceil - floor < 0.2:
            continue
        r = HybridRetriever(docs, embedder=embedder, dense_floor=floor, dense_ceil=ceil)
        taus = []
        for i in range(10, 41):
            tau = i / 50
            m = evaluate(r, dev, threshold=tau)["metrics"]
            taus.append((tau, m))
        admissible = [(tau, m) for tau, m in taus if m["answered_when_answerable"] >= MIN_ANSWERED_DEV]
        if not admissible:
            continue
        best_refusal = max(m["abstention_on_out_of_scope"] for _, m in admissible)
        shortlist = [(tau, m) for tau, m in admissible if m["abstention_on_out_of_scope"] == best_refusal]
        tau, m = max(shortlist, key=lambda x: x[1]["mrr"])
        results.append((best_refusal, m["mrr"], floor, ceil, tau, m, m["answered_when_answerable"]))

    # refusal first, then keep as many answerable questions as possible, then ranking
    results.sort(key=lambda r: (-r[0], -r[6], -r[1]))
    print("top configs on dev (refusal, MRR, floor, ceil, tau):")
    for row in results[:6]:
        print(f"  refusal={row[0]:.3f} mrr={row[1]:.3f} floor={row[2]:.2f} ceil={row[3]:.2f} tau={row[4]:.2f} "
              f"answered={row[5]['answered_when_answerable']:.3f}")

    if not results:
        print("no admissible config")
        return

    refusal, mrr, floor, ceil, tau, _, answered_dev = results[0]
    print(f"\nchosen: floor={floor:.2f} ceil={ceil:.2f} tau={tau:.2f}")
    r = HybridRetriever(docs, embedder=embedder, dense_floor=floor, dense_ceil=ceil)
    for name, qs in (("dev", dev), ("test", test), ("all", dev + test)):
        m = evaluate(r, qs, threshold=tau)["metrics"]
        print(f"  {name}: Recall@5={m['recall_at_5']} MRR={m['mrr']} "
              f"answered={m['answered_when_answerable']} refused={m['abstention_on_out_of_scope']}")


if __name__ == "__main__":
    main()
