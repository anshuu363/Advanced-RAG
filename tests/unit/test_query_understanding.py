import json
from pathlib import Path

import pytest

from advrag.core.models import Chunk, QueryIntent, RetrievalSource, ScoredChunk
from advrag.llm.fake import FakeLLM, replay
from advrag.llm.types import LLMRequest
from advrag.query.analyzer import ANALYZE_SCHEMA, HydeGenerator, QueryAnalyzer
from advrag.retrieval.retrievers import MultiQueryRetriever


def analysis(intent: str, queries: list[str]) -> str:
    return json.dumps({"intent": intent, "queries": queries})


async def test_analyzer_parses_decomposition_and_tags_the_request() -> None:
    llm = FakeLLM([analysis("comparison", ["FLARE query", "IRCoT query"])])
    result = await QueryAnalyzer(llm).analyze("How do FLARE and IRCoT differ?")
    assert result.intent is QueryIntent.COMPARISON
    assert result.queries == ["FLARE query", "IRCoT query"]
    request = llm.calls[0]
    assert request.tag == "query_analysis"
    assert request.json_schema == ANALYZE_SCHEMA
    assert request.messages[-1].content == "How do FLARE and IRCoT differ?"


async def test_out_of_scope_keeps_no_queries() -> None:
    result = await QueryAnalyzer(FakeLLM([analysis("out_of_scope", [])])).analyze("Weather?")
    assert result.intent is QueryIntent.OUT_OF_SCOPE
    assert result.queries == []


@pytest.mark.parametrize(
    "bad_response",
    ["not json", analysis("unknown_intent", ["x"]), json.dumps({"intent": "factoid"})],
)
async def test_unusable_response_falls_back_to_the_question(bad_response: str) -> None:
    result = await QueryAnalyzer(FakeLLM([bad_response])).analyze("What is RRF?")
    assert result.intent is QueryIntent.FACTOID
    assert result.queries == ["What is RRF?"]


async def test_in_scope_answer_without_queries_searches_the_question() -> None:
    result = await QueryAnalyzer(FakeLLM([analysis("factoid", [])])).analyze("What is RRF?")
    assert result.queries == ["What is RRF?"]


async def test_hyde_returns_the_stripped_passage() -> None:
    llm = FakeLLM(["  RRF sums reciprocal ranks.  "])
    assert await HydeGenerator(llm).passage("What is RRF?") == "RRF sums reciprocal ranks."
    assert llm.calls[0].tag == "hyde"


async def test_replay_serves_recorded_responses_and_rejects_unknown(tmp_path: Path) -> None:
    path = tmp_path / "recorded.jsonl"
    path.write_text(json.dumps({"tag": "hyde", "input": "Q1", "output": "passage"}) + "\n")
    llm = FakeLLM(replay(path))
    response = await llm.complete(LLMRequest.single("Q1", tag="hyde"))
    assert response.text == "passage"
    with pytest.raises(KeyError, match="No recorded 'hyde' response"):
        await llm.complete(LLMRequest.single("Q2", tag="hyde"))


# --- multi-query retrieval --------------------------------------------------------------------


def chunk(i: int) -> Chunk:
    return Chunk(id=f"c{i}", document_id="d", text=f"text {i}", chunk_index=i)


class TableRetriever:
    """Returns a fixed ranking per query string and records the queries it was asked."""

    def __init__(self, table: dict[str, list[int]]) -> None:
        self.table = table
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int, filters: object = None) -> list[ScoredChunk]:
        self.queries.append(query)
        return [
            ScoredChunk(chunk=chunk(i), score=1.0, source=RetrievalSource.DENSE, rank=r)
            for r, i in enumerate(self.table.get(query, [])[:k], start=1)
        ]


def test_multi_query_fuses_one_search_per_query() -> None:
    base = TableRetriever({"q": [1, 2], "entity A": [3, 1], "entity B": [4]})
    retriever = MultiQueryRetriever(base, lambda q: [q, "entity A", "entity B", "entity A"])
    hits = retriever.retrieve("q", k=3)
    assert base.queries == ["q", "entity A", "entity B"]  # duplicates removed
    assert hits[0].chunk.id == "c1"  # found by two of the searches
    assert {h.chunk.id for h in hits} == {"c1", "c3", "c4"}


def test_multi_query_with_single_or_no_query() -> None:
    base = TableRetriever({"q": [1, 2]})
    assert [h.chunk.id for h in MultiQueryRetriever(base, lambda q: [q]).retrieve("q", 2)] == [
        "c1",
        "c2",
    ]
    assert MultiQueryRetriever(base, lambda q: []).retrieve("q", 2) == []  # out of scope
