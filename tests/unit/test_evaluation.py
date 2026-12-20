import math
from pathlib import Path

import pytest

from advrag.core.models import Chunk, RetrievalSource, ScoredChunk
from advrag.evaluation.datasets import (
    EvalQuestion,
    Evidence,
    hotpotqa_to_eval,
    is_relevant,
    load_questions,
    unmatched_evidence,
)
from advrag.evaluation.metrics import evaluate, score_ranking
from advrag.ingestion.pipeline import save_jsonl

KS = (1, 2, 3)


def chunk(cid: str, text: str, doc: str = "d1") -> Chunk:
    return Chunk(id=cid, document_id=doc, text=text, chunk_index=0)


def question(*evidence: Evidence, qtype: str = "factoid") -> EvalQuestion:
    return EvalQuestion(id="q", question="?", type=qtype, evidence=evidence, source="test")


A = Evidence(document_id="d1", quote="alpha  BETA")
B = Evidence(document_id="d2", quote=None)


def test_relevance_matches_quote_ignoring_case_and_spacing() -> None:
    assert is_relevant(chunk("c", "x Alpha\nbeta y"), A)
    assert not is_relevant(chunk("c", "x Alpha\nbeta y", doc="other"), A)  # wrong document
    assert not is_relevant(chunk("c", "alpha gamma"), A)
    assert is_relevant(chunk("c", "anything", doc="d2"), B)  # no quote: whole document counts


def test_perfect_ranking_scores_one() -> None:
    ranking = [chunk("1", "alpha beta"), chunk("2", "z", doc="d2")]
    s = score_ranking(ranking, question(A, B), KS)
    assert s["recall@2"] == s["all_found@2"] == s["ndcg@2"] == s["mrr"] == 1.0
    assert s["recall@1"] == 0.5
    assert s["all_found@1"] == 0.0


def test_metrics_for_a_late_hit() -> None:
    ranking = [chunk("1", "noise"), chunk("2", "noise"), chunk("3", "alpha beta")]
    s = score_ranking(ranking, question(A), KS)
    assert s["mrr"] == pytest.approx(1 / 3)
    assert s["recall@2"] == 0.0
    assert s["recall@3"] == 1.0
    assert s["ndcg@3"] == pytest.approx(1 / math.log2(4))


def test_duplicate_evidence_does_not_inflate_ndcg() -> None:
    # Overlapping fixed-size windows can contain the same quote twice.
    ranking = [chunk("1", "alpha beta"), chunk("2", "alpha beta again")]
    s = score_ranking(ranking, question(A), KS)
    assert s["ndcg@2"] == 1.0
    assert s["recall@2"] == 1.0


def test_no_hits_scores_zero() -> None:
    s = score_ranking([chunk("1", "noise")], question(A), KS)
    assert s["mrr"] == s["recall@3"] == s["ndcg@3"] == 0.0


class FixedRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def retrieve(self, query: str, k: int, filters: object = None) -> list[ScoredChunk]:
        return [
            ScoredChunk(chunk=c, score=1.0, source=RetrievalSource.DENSE, rank=i)
            for i, c in enumerate(self.chunks[:k], start=1)
        ]


def test_evaluate_groups_by_type_and_skips_out_of_scope() -> None:
    questions = [
        question(A),
        question(B, qtype="comparison"),
        question(qtype="out_of_scope"),  # no evidence: not scored
    ]
    summary = evaluate(FixedRetriever([chunk("1", "alpha beta")]), questions, ks=(1,))
    assert summary["all"]["n"] == 2
    assert summary["all"]["recall@1"] == 0.5
    assert summary["factoid"]["recall@1"] == 1.0
    assert summary["comparison"]["recall@1"] == 0.0
    assert "out_of_scope" not in summary
    assert summary["all"]["latency_ms_median"] >= 0


def test_unmatched_evidence_reports_bad_quotes(tmp_path: Path) -> None:
    good, bad = question(A), question(Evidence(document_id="d1", quote="not there"))
    path = tmp_path / "q.jsonl"
    save_jsonl([good, bad], path)
    assert unmatched_evidence(load_questions(path), [chunk("1", "alpha beta")]) == ["q: not there"]


def test_hotpotqa_rows_become_a_pooled_corpus() -> None:
    row = {
        "id": "h1",
        "question": "Q?",
        "answer": "A",
        "type": "bridge",
        "supporting_facts": {"title": ["P1", "P2", "P1"], "sent_id": [0, 0, 1]},
        "context": {
            "title": ["P1", "P2", "P3"],
            "sentences": [["One.", " Two."], ["Three."], ["Four."]],
        },
    }
    second = {**row, "id": "h2"}  # same paragraphs: pooled, not duplicated
    chunks, questions = hotpotqa_to_eval([row, second])
    assert len(chunks) == 3
    assert chunks[0].text == "P1\n\nOne. Two."
    assert len(questions) == 2
    assert len(questions[0].evidence) == 2  # P1 listed twice in supporting facts
    assert is_relevant(chunks[1], questions[0].evidence[1])
