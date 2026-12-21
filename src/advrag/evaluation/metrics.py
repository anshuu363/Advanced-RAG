"""Retrieval metrics and the evaluation loop.

For a question with n evidence items and a ranked list of chunks:

* Recall@k      - fraction of the evidence items covered by the top k chunks.
* AllFound@k    - 1 if every evidence item is covered (what multi-hop questions need), else 0.
* MRR           - 1 / rank of the first relevant chunk (0 if none is retrieved).
* nDCG@k        - rewards relevant chunks near the top: a chunk gains 1 if it covers an evidence
                  item not covered higher up, discounted by log2(rank + 1), and the total is
                  divided by the best achievable score. Counting only *new* evidence keeps
                  duplicates (e.g. overlapping fixed-size windows) from inflating the score.
"""

from __future__ import annotations

import math
import re
import statistics
import time
from collections import defaultdict
from collections.abc import Sequence

from advrag.core.interfaces import Retriever
from advrag.core.models import Answer, Chunk, normalize
from advrag.evaluation.datasets import EvalQuestion, is_relevant


def score_ranking(
    ranking: Sequence[Chunk], question: EvalQuestion, ks: Sequence[int]
) -> dict[str, float]:
    n = len(question.evidence)
    covered: set[int] = set()
    new_at: list[int] = []  # how many evidence items each rank newly covers (0 or more)
    first_hit: int | None = None
    for rank, chunk in enumerate(ranking, start=1):
        hits = {i for i, ev in enumerate(question.evidence) if is_relevant(chunk, ev)}
        if hits and first_hit is None:
            first_hit = rank
        new_at.append(len(hits - covered))
        covered |= hits

    scores = {"mrr": 1.0 / first_hit if first_hit else 0.0}
    for k in ks:
        found = sum(new_at[:k])
        dcg = sum(1 / math.log2(r + 2) for r, g in enumerate(new_at[:k]) if g)
        ideal = sum(1 / math.log2(r + 2) for r in range(min(n, k)))
        scores[f"recall@{k}"] = found / n
        scores[f"all_found@{k}"] = float(found == n)
        scores[f"ndcg@{k}"] = dcg / ideal
    return scores


def evaluate(
    retriever: Retriever, questions: Sequence[EvalQuestion], ks: Sequence[int] = (1, 3, 5, 10)
) -> dict[str, dict[str, float]]:
    """Mean metrics over all answerable questions ("all") and per question type.

    Out-of-scope questions have no evidence, so retrieval metrics are undefined for them.
    """
    groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    latencies = []
    for q in questions:
        if not q.evidence:
            continue
        start = time.perf_counter()
        hits = retriever.retrieve(q.question, max(ks))
        latencies.append((time.perf_counter() - start) * 1000)
        scores = score_ranking([h.chunk for h in hits], q, ks)
        groups["all"].append(scores)
        groups[q.type].append(scores)

    summary = {
        name: {m: statistics.mean(s[m] for s in rows) for m in rows[0]} | {"n": len(rows)}
        for name, rows in groups.items()
    }
    summary["all"]["latency_ms_median"] = statistics.median(latencies)
    return summary


def contains_answer(text: str, gold: str) -> bool:
    """Whether a short gold answer appears in the answer text as whole words (punctuation
    ignored). A yes/no gold answer must be the first word, where the prompt asks for it."""

    def words(t: str) -> str:
        return " ".join(re.sub(r"[^\w\s]", " ", normalize(t)).split())

    if words(gold) in ("yes", "no"):
        return words(text).split()[:1] == [words(gold)]
    return f" {words(gold)} " in f" {words(text)} "


def score_answer(
    answer: Answer, sources: Sequence[Chunk], question: EvalQuestion
) -> dict[str, float]:
    """Citation quality of one answer to an answerable question.

    * evidence_retrieved  - 1 if every evidence item was among the sources shown to the LLM.
    * citation_recall     - fraction of the evidence items covered by the cited chunks.
    * citation_precision  - fraction of the cited chunks that contain labelled evidence (a lower
                            bound: a chunk can support a claim without being the labelled one).
                            Left out when nothing is cited.
    """
    cited_ids = {c.chunk_id for c in answer.citations}
    cited = [c for c in sources if c.id in cited_ids]

    def coverage(chunks: Sequence[Chunk]) -> float:
        found = sum(any(is_relevant(c, ev) for c in chunks) for ev in question.evidence)
        return found / len(question.evidence)

    scores = {
        "abstained": float(answer.abstained),
        "evidence_retrieved": float(coverage(sources) == 1),
        "citation_recall": coverage(cited),
    }
    if cited:
        hits = sum(any(is_relevant(c, ev) for ev in question.evidence) for c in cited)
        scores["citation_precision"] = hits / len(cited)
    return scores


def markdown_table(
    by_setup: dict[str, dict[str, dict[str, float]]], columns: Sequence[str], group: str = "all"
) -> list[str]:
    """One row per set-up for one question group, plus median latency when it was measured."""
    lines = ["| Set-up | " + " | ".join(columns) + " | Median latency |"]
    lines.append("|---" * (len(columns) + 2) + "|")
    for name, summary in by_setup.items():
        if group not in summary:
            continue
        row = summary[group]
        latency = f"{summary['all']['latency_ms_median']:.0f} ms"
        lines.append(
            f"| {name} | " + " | ".join(f"{row[c]:.3f}" for c in columns) + f" | {latency} |"
        )
    return lines
