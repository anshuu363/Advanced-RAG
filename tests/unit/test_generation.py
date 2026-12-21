import asyncio
import json
from pathlib import Path

import pytest

from advrag.core.models import Chunk, Query, QueryIntent, RetrievalSource, ScoredChunk, stable_id
from advrag.evaluation.datasets import EvalQuestion, Evidence
from advrag.evaluation.metrics import contains_answer, score_answer
from advrag.generation.generator import ABSTAIN_TEXT, ANSWER_SCHEMA, AnswerGenerator
from advrag.llm.fake import FakeLLM, replay
from advrag.llm.types import LLMRequest, LLMResponse
from advrag.pipeline import RagPipeline

TEXTS = [
    "RRF sums the reciprocal\nranks of each document.",
    "BM25 is a sparse keyword retriever.",
]


def hits() -> list[ScoredChunk]:
    return [
        ScoredChunk(
            chunk=Chunk(
                id=f"c{i}",
                document_id=f"d{i}",
                text=text,
                chunk_index=0,
                section_path=("2 Method",),
                metadata={"title": f"Paper {i}"},
            ),
            score=1.0,
            source=RetrievalSource.RERANKED,
            rank=i,
        )
        for i, text in enumerate(TEXTS, start=1)
    ]


def draft(*claims: tuple[str, list[tuple[int, str]]], missing: list[str] | None = None) -> str:
    return json.dumps(
        {
            "missing": missing or [],
            "claims": [
                {"text": text, "citations": [{"source": s, "quote": q} for s, q in cites]}
                for text, cites in claims
            ],
        }
    )


GOOD = ("RRF adds up reciprocal ranks.", [(1, "sums the reciprocal ranks")])
QUERY = Query(id="q1", text="What is RRF?")


async def test_answer_has_numbered_markers_and_citations_with_provenance() -> None:
    second = ("BM25 is sparse.", [(2, "a sparse keyword retriever")])
    llm = FakeLLM([draft(GOOD, second)])
    answer = await AnswerGenerator(llm).generate(QUERY, hits())
    assert answer.text == "RRF adds up reciprocal ranks. [1] BM25 is sparse. [2]"
    assert not answer.abstained
    assert [c.document_id for c in answer.citations] == ["d1", "d2"]
    request = llm.calls[0]
    assert request.tag == "answer"
    assert request.json_schema == ANSWER_SCHEMA
    prompt = request.messages[-1].content
    assert "[1] Paper 1 | 2 Method\nRRF sums" in prompt
    assert prompt.endswith("Question: What is RRF?")


@pytest.mark.parametrize(
    "citation",
    [
        (1, "multiplies the reciprocal ranks"),  # not in the source
        (2, "sums the reciprocal ranks"),  # real quote, wrong source
        (3, "sums the reciprocal ranks"),  # no such source
        (0, "sums the reciprocal ranks"),
        (1, "RRF"),  # too short to prove anything
    ],
)
async def test_claim_without_a_valid_citation_is_dropped(citation: tuple[int, str]) -> None:
    llm = FakeLLM([draft(GOOD, ("Made up.", [citation]))])
    answer = await AnswerGenerator(llm).generate(QUERY, hits())
    assert [c.text for c in answer.claims] == [GOOD[0]]


@pytest.mark.parametrize(
    "response", ["not json", '{"answer": "x"}', draft(), draft(("Made up.", [(1, "not in there")]))]
)
async def test_abstains_when_no_grounded_claim_is_left(response: str) -> None:
    answer = await AnswerGenerator(FakeLLM([response])).generate(QUERY, hits())
    assert answer.abstained
    assert answer.text == ABSTAIN_TEXT
    assert answer.claims == []


async def test_no_sources_means_no_llm_call() -> None:
    llm = FakeLLM()
    assert (await AnswerGenerator(llm).generate(QUERY, [])).abstained
    assert llm.calls == []


# --- pipeline -----------------------------------------------------------------------------------


class RecordingRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int, filters: object = None) -> list[ScoredChunk]:
        self.queries.append(query)
        return hits()[:k]


def verdicts(*values: str) -> str:
    return json.dumps(
        {"verdicts": [{"claim": i, "verdict": v} for i, v in enumerate(values, start=1)]}
    )


def scripted(intent: str, queries: list[str]) -> FakeLLM:
    responses = {
        "query_analysis": json.dumps({"intent": intent, "queries": queries}),
        "hyde": "hypothetical passage",
        "answer": draft(GOOD),
        "verify": verdicts("supported"),
    }
    return FakeLLM(lambda request: responses[request.tag])


@pytest.mark.parametrize(
    ("intent", "decompose", "expected"),
    [
        ("factoid", True, ["Q?", "hypothetical passage"]),
        ("comparison", False, ["Q?", "hypothetical passage"]),
        ("comparison", True, ["Q?", "hypothetical passage", "sub 1", "sub 2"]),
    ],
)
async def test_pipeline_decomposes_only_when_asked_and_needed(
    intent: str, decompose: bool, expected: list[str]
) -> None:
    retriever = RecordingRetriever()
    llm = scripted(intent, ["sub 1", "sub 2"])
    result = await RagPipeline(retriever, llm, decompose=decompose).answer("Q?")
    assert retriever.queries == expected
    assert result.answer.text.endswith("[1]")
    assert result.answer.trace_id == result.tracer.trace_id
    names = [s["name"] for s in result.tracer.export()]
    assert names == ["answer_question", "analyze", "hyde", "retrieve", "generate", "verify"]


async def test_pipeline_declines_out_of_scope_without_searching() -> None:
    retriever, llm = RecordingRetriever(), scripted(QueryIntent.OUT_OF_SCOPE.value, [])
    result = await RagPipeline(retriever, llm).answer("Weather?")
    assert result.answer.abstained
    assert result.hits == []
    assert retriever.queries == []
    assert [c.tag for c in llm.calls] == ["query_analysis", "hyde"]


async def test_analysis_and_hyde_run_at_the_same_time() -> None:
    running, most = 0, 0

    class SlowLLM(FakeLLM):
        async def complete(self, request: LLMRequest) -> LLMResponse:
            nonlocal running, most
            running += 1
            most = max(most, running)
            await asyncio.sleep(0.01)
            running -= 1
            return await super().complete(request)

    responses = {
        "query_analysis": '{"intent": "out_of_scope", "queries": []}',
        "hyde": "passage",
    }
    llm = SlowLLM(lambda request: responses[request.tag])
    await RagPipeline(RecordingRetriever(), llm).answer("Q?")
    assert most == 2


# --- evaluation ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "gold", "expected"),
    [
        ("Yes, both were American. [1]", "yes", True),
        ("No, yes is wrong.", "yes", False),
        ("He managed from 1986 to 2013. [1]", "1986 to 2013", True),
        ("The Animorphs series.", "Animorph", False),
        ("Arthur's Magazine, first.", "Arthur's Magazine", True),
    ],
)
def test_contains_answer(text: str, gold: str, expected: bool) -> None:
    assert contains_answer(text, gold) is expected


async def test_score_answer_measures_citations_against_evidence() -> None:
    answer = await AnswerGenerator(FakeLLM([draft(GOOD)])).generate(QUERY, hits())
    question = EvalQuestion(
        id="1",
        question="Q?",
        type="comparison",
        evidence=(Evidence(document_id="d1"), Evidence(document_id="d2")),
        source="test",
    )
    sources = [h.chunk for h in hits()]
    assert score_answer(answer, sources, question) == {
        "abstained": 0.0,
        "evidence_retrieved": 1.0,
        "citation_recall": 0.5,
        "citation_precision": 1.0,
    }


async def test_replay_matches_long_inputs_by_hash(tmp_path: Path) -> None:
    path = tmp_path / "recorded.jsonl"
    path.write_text(json.dumps({"tag": "answer", "input": stable_id("long"), "output": "ok"}))
    llm = FakeLLM(replay(path))
    assert (await llm.complete(LLMRequest.single("long", tag="answer"))).text == "ok"
    with pytest.raises(KeyError):
        await llm.complete(LLMRequest.single("long, but changed", tag="answer"))
