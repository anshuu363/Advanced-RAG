"""Evaluation questions and relevance labels.

Relevance is defined by *evidence*, not by chunk ids: an evidence item is a document plus an
optional verbatim quote, and a chunk is relevant to it if it comes from that document and contains
the quote. Chunk ids change whenever the chunker changes, but quotes do not, so one labelled set
can compare chunking strategies fairly. Without a quote, any chunk of the document counts (used
for HotpotQA, where each paragraph is its own document and chunk).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from advrag.core.models import Chunk, SourceSpan, stable_id


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Evidence(_Frozen):
    document_id: str
    quote: str | None = None
    """Verbatim text from the document that supports the answer (case and spacing ignored)."""


class EvalQuestion(_Frozen):
    id: str
    question: str
    answer: str | None = None
    type: str
    """factoid | multi_hop | comparison | out_of_scope (HotpotQA: bridge | comparison)."""
    evidence: tuple[Evidence, ...] = ()
    """Empty for out-of-scope questions: the right behaviour is to decline (Phase 6)."""
    source: str


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def is_relevant(chunk: Chunk, evidence: Evidence) -> bool:
    if chunk.document_id != evidence.document_id:
        return False
    return evidence.quote is None or normalize(evidence.quote) in normalize(chunk.text)


def load_questions(path: Path) -> list[EvalQuestion]:
    with path.open(encoding="utf-8") as f:
        return [EvalQuestion.model_validate_json(line) for line in f if line.strip()]


def unmatched_evidence(questions: Iterable[EvalQuestion], chunks: Sequence[Chunk]) -> list[str]:
    """Evidence items that no chunk satisfies: labelling mistakes, or quotes split by a chunker."""
    problems = []
    for q in questions:
        for ev in q.evidence:
            if not any(is_relevant(c, ev) for c in chunks):
                problems.append(f"{q.id}: {ev.quote or ev.document_id}")
    return problems


# --------------------------------------------------------------------------------------------
# HotpotQA (distractor setting)
# --------------------------------------------------------------------------------------------


def hotpotqa_to_eval(rows: Iterable[dict[str, Any]]) -> tuple[list[Chunk], list[EvalQuestion]]:
    """Pool every question's 10 paragraphs (2 gold + 8 distractors) into one corpus.

    Each paragraph becomes one chunk ("Title" header + text, like our structure chunks), with the
    Wikipedia title as its document. A question's evidence is its two supporting paragraphs, so
    "found both" measures whether multi-hop retrieval got everything it needs.
    """
    chunks: dict[str, Chunk] = {}
    questions = []
    for row in rows:
        for title, sentences in zip(
            row["context"]["title"], row["context"]["sentences"], strict=True
        ):
            doc_id = stable_id("hotpotqa", title)
            if doc_id not in chunks:
                body = "".join(sentences).strip()
                chunks[doc_id] = Chunk(
                    id=doc_id,
                    document_id=doc_id,
                    text=f"{title}\n\n{body}",
                    chunk_index=0,
                    section_path=(title,),
                    span=SourceSpan(),
                    word_count=len(body.split()),
                    metadata={"title": title, "source": "hotpotqa", "sections_spanned": 1},
                )
        gold_titles = dict.fromkeys(row["supporting_facts"]["title"])  # ordered, de-duplicated
        questions.append(
            EvalQuestion(
                id=row["id"],
                question=row["question"],
                answer=row["answer"],
                type=row["type"],
                evidence=tuple(Evidence(document_id=stable_id("hotpotqa", t)) for t in gold_titles),
                source="hotpotqa",
            )
        )
    return list(chunks.values()), questions


# --------------------------------------------------------------------------------------------
# Placeholder: LLM-generated questions (needs the Anthropic API, added later)
# --------------------------------------------------------------------------------------------

QUESTION_PROMPT = """\
You write evaluation questions for a retrieval system over research papers.
Given the passage below, write one question that the passage answers, as a reader of the paper
would ask it (paraphrase; do not copy distinctive phrases). Return JSON:
{{"question": "...", "answer": "...", "quote": "<8-20 words copied verbatim from the passage>"}}

Paper: {title}
Section: {section}
Passage:
{text}
"""


async def generate_questions_with_llm(chunks: Sequence[Chunk], n: int) -> list[EvalQuestion]:
    """Placeholder. The arXiv questions in data/eval/arxiv_questions.jsonl were written by hand
    (with Claude Code's help) and checked against the corpus. When the Anthropic client is added,
    this will sample ``n`` chunks, send QUESTION_PROMPT through BudgetedLLM, validate each quote
    with :func:`unmatched_evidence`, and keep only the questions that pass."""
    raise NotImplementedError("LLM question generation needs the Anthropic API client")
