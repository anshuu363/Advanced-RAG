"""Run the full pipeline and score its cited answers, without and with self-correction.

Uses a fixed subset, because every answer had to be written offline from the exact sources the
pipeline retrieved: all non-factoid arXiv questions plus every 4th factoid, and the first 30
HotpotQA questions. The LLM is replaced by recorded responses (no API calls); if retrieval
changes, the recorded answers no longer match their sources and the run fails loudly.

Usage:
    uv run python scripts/evaluate_generation.py
"""

from __future__ import annotations

import asyncio
import json
import statistics
from pathlib import Path
from typing import Any

from advrag.config import load_settings
from advrag.evaluation.datasets import EvalQuestion, load_questions
from advrag.evaluation.metrics import contains_answer, score_answer
from advrag.evaluation.search_cache import CachedRetriever
from advrag.generation.generator import source_label
from advrag.ingestion.pipeline import load_chunks
from advrag.llm.fake import FakeLLM, replay
from advrag.pipeline import RagPipeline
from advrag.retrieval import build_retriever, open_store

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {  # name: (questions, chunks, Qdrant collection)
    "arxiv": ("arxiv_questions.jsonl", "chunks_structure.jsonl", "chunks_structure"),
    "hotpotqa": ("hotpotqa_dev200.jsonl", "chunks_hotpotqa.jsonl", "hotpotqa"),
}


SETUPS = {"no retry": 0, "self-correction": 2}  # name: max_retries


def subset(dataset: str, questions: list[EvalQuestion]) -> list[EvalQuestion]:
    if dataset == "hotpotqa":
        return questions[:30]
    factoid = [q for q in questions if q.type == "factoid"]
    return factoid[::4] + [q for q in questions if q.type != "factoid"]


async def run(
    pipeline: RagPipeline, llm: FakeLLM, questions: list[EvalQuestion]
) -> list[dict[str, Any]]:
    rows = []
    for q in questions:
        calls_before = len(llm.calls)
        result = await pipeline.answer(q.question)
        answer, sources = result.answer, [h.chunk for h in result.hits]
        row: dict[str, Any] = {
            "question": q.question,
            "type": q.type,
            "gold": q.answer,
            "answer": answer.text,
            "sources": {f"[{i}]": source_label(c) for i, c in enumerate(sources, start=1)},
            "abstained": float(answer.abstained),
            "retries": float(result.retries),
            "llm_calls": float(len(llm.calls) - calls_before),
            "still_missing": answer.missing,
        }
        if q.evidence:
            row |= score_answer(answer, sources, q)
        if q.source == "hotpotqa" and q.answer:  # short answers, so string matching is meaningful
            row["contains_gold"] = float(contains_answer(answer.text, q.answer))
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[str]:
    columns = [
        "abstained",
        "evidence_retrieved",
        "citation_recall",
        "citation_precision",
        "contains_gold",
        "retries",
        "llm_calls",
    ]
    lines = ["| Questions | n | " + " | ".join(columns) + " |", "|---" * (len(columns) + 2) + "|"]
    answerable = [r for r in rows if r["type"] != "out_of_scope"]
    groups = {"all answerable": answerable}
    groups |= {
        t: [r for r in rows if r["type"] == t] for t in dict.fromkeys(r["type"] for r in rows)
    }
    for name, group in groups.items():
        cells = []
        for column in columns:
            values = [r[column] for r in group if column in r]
            cells.append(f"{statistics.mean(values):.2f}" if values else "-")
        lines.append(f"| {name} | {len(group)} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    llm = FakeLLM(replay(ROOT / "data/eval/recorded_llm_responses.jsonl"), model="recorded")
    base = load_settings().retrieval
    results: dict[str, dict[str, list[dict[str, Any]]]] = {}
    lines: list[str] = []
    for dataset, (questions_file, chunks_file, collection) in DATASETS.items():
        questions = subset(dataset, load_questions(ROOT / "data/eval" / questions_file))
        cfg = base.model_copy(update={"collection": collection})
        store = open_store(cfg)
        chunks = load_chunks(ROOT / "data/processed" / chunks_file)
        search = CachedRetriever(
            build_retriever(cfg, chunks, store), cfg, chunks, ROOT / "data/processed"
        )
        results[dataset] = {}
        for setup, max_retries in SETUPS.items():
            pipeline = RagPipeline(search, llm, max_retries=max_retries)
            rows = asyncio.run(run(pipeline, llm, questions))
            results[dataset][setup] = rows
            table = summarize(rows)
            lines += [f"### {dataset}: {setup}\n", *table, ""]
            print("\n".join([f"{dataset}: {setup}", *table]), flush=True)
        store.close()

    out = ROOT / "results"
    (out / "generation.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    (out / "generation.md").write_text("\n".join(lines).strip() + "\n")
    print(f"\nWrote {out / 'generation.md'}")


if __name__ == "__main__":
    main()
