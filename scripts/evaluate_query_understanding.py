"""Measure what query understanding adds on top of the default retriever (hybrid + rerank).

Compares four ways of turning a question into searches:
    question only | + rewrite/decompose | + HyDE | + both
and reports intent-classification agreement with the labelled question types.

The LLM is replaced by recorded responses (data/eval/recorded_llm_responses.jsonl), written
offline for every evaluation question, so this runs with no API calls. Pass --live once the
Anthropic client exists to regenerate them (placeholder).

Usage:
    uv run python scripts/evaluate_query_understanding.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path

from advrag.config import load_settings
from advrag.core.models import QueryIntent
from advrag.evaluation.datasets import EvalQuestion, load_questions
from advrag.evaluation.metrics import evaluate, markdown_table
from advrag.evaluation.search_cache import CachedRetriever
from advrag.ingestion.pipeline import load_chunks
from advrag.llm.fake import FakeLLM, replay
from advrag.query.analyzer import HydeGenerator, QueryAnalysis, QueryAnalyzer
from advrag.retrieval import build_retriever, open_store
from advrag.retrieval.retrievers import MultiQueryRetriever

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {  # name: (questions, chunks, Qdrant collection)
    "arxiv/structure": ("arxiv_questions.jsonl", "chunks_structure.jsonl", "chunks_structure"),
    "hotpotqa": ("hotpotqa_dev200.jsonl", "chunks_hotpotqa.jsonl", "hotpotqa"),
}
COLUMNS = ["recall@1", "recall@5", "recall@10", "all_found@10", "mrr", "ndcg@10"]
# Labelled question type -> the intent the analyzer should predict.
EXPECTED_INTENT = {
    "factoid": QueryIntent.FACTOID,
    "comparison": QueryIntent.COMPARISON,
    "multi_hop": QueryIntent.MULTI_HOP,
    "out_of_scope": QueryIntent.OUT_OF_SCOPE,
    "bridge": QueryIntent.MULTI_HOP,
}

Plan = tuple[QueryAnalysis, str]  # (analysis, HyDE passage)


async def plan_all(questions: Sequence[EvalQuestion], llm: FakeLLM) -> dict[str, Plan]:
    analyzer, hyde = QueryAnalyzer(llm), HydeGenerator(llm)

    async def plan(q: EvalQuestion) -> Plan:
        analysis = await analyzer.analyze(q.question)
        passage = await hyde.passage(q.question) if analysis.queries else ""
        return analysis, passage

    plans = await asyncio.gather(*(plan(q) for q in questions))
    return {q.question: p for q, p in zip(questions, plans, strict=True)}


def expanders(plans: dict[str, Plan]) -> dict[str, Callable[[str], list[str]]]:
    def queries(question: str, sub: bool, hyde: bool) -> list[str]:
        analysis, passage = plans[question]
        if not analysis.queries:
            return []  # out of scope: retrieve nothing
        return [question] + (analysis.queries if sub else []) + ([passage] if hyde else [])

    return {
        "question only": lambda q: queries(q, sub=False, hyde=False),
        "+ rewrite/decompose": lambda q: queries(q, sub=True, hyde=False),
        "+ HyDE": lambda q: queries(q, sub=False, hyde=True),
        "+ both": lambda q: queries(q, sub=True, hyde=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="use the real LLM (not yet available)")
    args = parser.parse_args()
    if args.live:
        raise SystemExit("Live LLM calls need the Anthropic client, which is added in a later step")

    llm = FakeLLM(replay(ROOT / "data/eval/recorded_llm_responses.jsonl"), model="recorded")
    base = load_settings().retrieval
    results: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    intent_rows = []
    for dataset, (questions_file, chunks_file, collection) in DATASETS.items():
        questions = load_questions(ROOT / "data/eval" / questions_file)
        plans = asyncio.run(plan_all(questions, llm))
        agree = sum(plans[q.question][0].intent is EXPECTED_INTENT[q.type] for q in questions)
        intent_rows.append(
            f"| {dataset} | {agree}/{len(questions)} ({agree / len(questions):.0%}) |"
        )

        cfg = base.model_copy(
            update={"chunks_file": ROOT / "data/processed" / chunks_file, "collection": collection}
        )
        chunks, store = load_chunks(cfg.chunks_file), open_store(cfg)
        results[dataset] = {}
        search = CachedRetriever(
            build_retriever(cfg, chunks, store), cfg, chunks, ROOT / "data/processed"
        )
        search.base.retrieve("warm-up", 1)  # load the models before any search is timed
        for name, expand in expanders(plans).items():
            retriever = MultiQueryRetriever(search, expand, cfg.candidates, cfg.rrf_k)
            results[dataset][name] = evaluate(retriever, questions)
            row = results[dataset][name]["all"]
            row["latency_ms_median"] = statistics.median(
                search.search_ms(expand(q.question)) for q in questions if q.evidence
            )
            print(
                f"{dataset:16} {name:20} R@5 {row['recall@5']:.3f}  MRR {row['mrr']:.3f}",
                flush=True,
            )
        store.close()

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "query_understanding.json").write_text(json.dumps(results, indent=2))
    lines = ["### Intent agreement with labelled question types\n", "| Dataset | Agreement |"]
    lines += ["|---|---|", *intent_rows]
    for dataset, by_setup in results.items():
        groups = [g for g in next(iter(by_setup.values())) if g != "all"]
        for group in ["all", *groups]:
            n = next(iter(by_setup.values()))[group]["n"]
            lines += [f"\n### {dataset}: {group} ({n:.0f} questions)\n"]
            lines += markdown_table(by_setup, COLUMNS, group)
    (out / "query_understanding.md").write_text("\n".join(lines).strip() + "\n")
    print(f"\nWrote {out / 'query_understanding.md'}")


if __name__ == "__main__":
    main()
