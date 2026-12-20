"""Compare retrieval set-ups on the labelled question sets and write a results table.

Runs every (dataset, retrieval set-up) pair below and saves results/retrieval.json and
results/retrieval.md. Each dataset needs its Qdrant collection built first (see build_index.py).

Usage:
    uv run python scripts/evaluate_retrieval.py
    uv run python scripts/evaluate_retrieval.py --no-rerank     # skip the slow reranked runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from advrag.config import load_settings
from advrag.evaluation.datasets import load_questions
from advrag.evaluation.metrics import evaluate
from advrag.ingestion.pipeline import load_chunks
from advrag.retrieval import build_retriever, open_store

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {  # name: (questions, chunks, Qdrant collection)
    "arxiv/structure": ("arxiv_questions.jsonl", "chunks_structure.jsonl", "chunks_structure"),
    "arxiv/fixed": ("arxiv_questions.jsonl", "chunks_fixed.jsonl", "chunks_fixed"),
    "hotpotqa": ("hotpotqa_dev200.jsonl", "chunks_hotpotqa.jsonl", "hotpotqa"),
}
COLUMNS = ["recall@1", "recall@5", "recall@10", "all_found@10", "mrr", "ndcg@10"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    base = load_settings().retrieval
    setups = [("dense", None), ("sparse", None), ("hybrid", None)]
    if not args.no_rerank:
        setups.append(("hybrid", base.reranker_model))

    results: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for dataset, (questions_file, chunks_file, collection) in DATASETS.items():
        questions = load_questions(ROOT / "data/eval" / questions_file)
        cfg = base.model_copy(
            update={"chunks_file": ROOT / "data/processed" / chunks_file, "collection": collection}
        )
        chunks = load_chunks(cfg.chunks_file)
        store = open_store(cfg)
        results[dataset] = {}
        for mode, reranker in setups:
            name = mode + (" + rerank" if reranker else "")
            setup = cfg.model_copy(update={"mode": mode, "reranker_model": reranker})
            results[dataset][name] = evaluate(build_retriever(setup, chunks, store), questions)
            row = results[dataset][name]["all"]
            print(f"{dataset:16} {name:16} R@5 {row['recall@5']:.3f}  MRR {row['mrr']:.3f}")
        store.close()

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "retrieval.json").write_text(json.dumps(results, indent=2))
    lines = []
    for dataset, by_setup in results.items():
        n = next(iter(by_setup.values()))["all"]["n"]
        lines += [f"\n### {dataset} ({n:.0f} questions)\n"]
        lines += ["| Set-up | " + " | ".join(COLUMNS) + " | Median latency |"]
        lines += ["|---" * (len(COLUMNS) + 2) + "|"]
        for name, summary in by_setup.items():
            row = summary["all"]
            cells = " | ".join(f"{row[c]:.3f}" for c in COLUMNS)
            lines.append(f"| {name} | {cells} | {row['latency_ms_median']:.0f} ms |")
    (out / "retrieval.md").write_text("\n".join(lines).strip() + "\n")
    print(f"\nWrote {out / 'retrieval.md'}")


if __name__ == "__main__":
    main()
