"""Measure what faster reranking costs in quality: model precision x number of candidates scored.

Quality uses every question, searched with the question and its HyDE passage as in the pipeline.
Latency is timed separately on a few questions, one search at a time. Each (query, chunk) pair is
scored once per model and reused for the smaller depths, which gives exactly the same rankings.

Usage:
    uv run python scripts/evaluate_efficiency.py
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Sequence
from pathlib import Path

from advrag.config import load_settings
from advrag.core.interfaces import Reranker
from advrag.core.models import RetrievalSource, ScoredChunk
from advrag.evaluation.datasets import load_questions
from advrag.evaluation.metrics import evaluate, markdown_table
from advrag.ingestion.pipeline import load_chunks
from advrag.retrieval import build_retriever, open_store
from advrag.retrieval.encoders import CrossEncoderReranker
from advrag.retrieval.retrievers import MultiQueryRetriever, RerankedRetriever

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {  # name: (questions, chunks, Qdrant collection)
    "arxiv": ("arxiv_questions.jsonl", "chunks_structure.jsonl", "chunks_structure"),
    "hotpotqa": ("hotpotqa_dev200.jsonl", "chunks_hotpotqa.jsonl", "hotpotqa"),
}
MODELS = {"fp32": "onnx/model.onnx", "int8": "onnx/model_quantized.onnx"}
DEPTHS = [30, 20, 15, 10]  # deepest first, so the others reuse its scores
COLUMNS = ["recall@5", "recall@10", "all_found@10", "mrr", "ndcg@10"]
TIMED_QUESTIONS = 12


class ReusedScores:
    """A reranker that scores each (query, chunk) pair only once."""

    def __init__(self, base: Reranker) -> None:
        self.base = base
        self.scores: dict[tuple[str, str], float] = {}

    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        new = [c for c in candidates if (query, c.chunk.id) not in self.scores]
        for hit in self.base.rerank(query, new, len(new)):
            self.scores[(query, hit.chunk.id)] = hit.score
        ranked = sorted(candidates, key=lambda c: -self.scores[(query, c.chunk.id)])[:top_k]
        return [
            ScoredChunk(
                chunk=c.chunk,
                score=self.scores[(query, c.chunk.id)],
                source=RetrievalSource.RERANKED,
                rank=i,
            )
            for i, c in enumerate(ranked, start=1)
        ]


def main() -> None:
    base_cfg = load_settings().retrieval.model_copy(update={"reranker_model": None})
    model_name = load_settings().retrieval.reranker_model
    assert model_name is not None
    with (ROOT / "data/eval/recorded_llm_responses.jsonl").open() as f:
        passages = {r["input"]: r["output"] for r in map(json.loads, f) if r["tag"] == "hyde"}

    def queries(question: str) -> list[str]:
        return [question, passages[question]]

    results: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    lines: list[str] = []
    for dataset, (questions_file, chunks_file, collection) in DATASETS.items():
        questions = [q for q in load_questions(ROOT / "data/eval" / questions_file) if q.evidence]
        timed = questions[:: len(questions) // TIMED_QUESTIONS][:TIMED_QUESTIONS]
        cfg = base_cfg.model_copy(update={"collection": collection})
        store = open_store(cfg)
        first_stage = build_retriever(
            cfg, load_chunks(ROOT / "data/processed" / chunks_file), store
        )
        results[dataset] = {}
        for precision, model_file in MODELS.items():
            reranker = CrossEncoderReranker(model_name, model_file)
            reused = ReusedScores(reranker)
            RerankedRetriever(first_stage, reranker, 1).retrieve("warm-up", 1)
            for depth in DEPTHS:
                search = MultiQueryRetriever(
                    RerankedRetriever(first_stage, reused, depth), queries, cfg.candidates
                )
                summary = evaluate(search, questions)
                search.base = RerankedRetriever(first_stage, reranker, depth)
                times = []
                for q in timed:
                    start = time.perf_counter()
                    search.retrieve(q.question, 8)
                    times.append((time.perf_counter() - start) * 1000)
                row = summary["all"]
                row["latency_ms_median"] = statistics.median(times)
                name = f"{precision}, top {depth}"
                results[dataset][name] = summary
                print(
                    f"{dataset:9} {name:12} R@10 {row['recall@10']:.3f}  "
                    f"nDCG {row['ndcg@10']:.3f}  {row['latency_ms_median']:.0f} ms",
                    flush=True,
                )
        store.close()
        lines += [f"### {dataset} ({len(questions)} questions)\n"]
        lines += [*markdown_table(results[dataset], COLUMNS), ""]

    out = ROOT / "results"
    (out / "efficiency.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "efficiency.md").write_text("\n".join(lines).strip() + "\n")
    print(f"\nWrote {out / 'efficiency.md'}")


if __name__ == "__main__":
    main()
