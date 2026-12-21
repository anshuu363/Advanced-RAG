"""Claim verification and the retry loop."""

import json
from pathlib import Path

import pytest

from advrag.config import RetrievalSettings
from advrag.core.models import (
    Chunk,
    Citation,
    Claim,
    Query,
    RetrievalSource,
    ScoredChunk,
    SupportVerdict,
)
from advrag.evaluation.search_cache import CachedRetriever
from advrag.generation.generator import build_answer
from advrag.generation.verifier import ClaimVerifier
from advrag.llm.fake import FakeLLM
from advrag.pipeline import PipelineResult, RagPipeline

QUERY = Query(id="q", text="Q?")
CHUNKS = [
    Chunk(id=f"c{i}", document_id=f"d{i}", text=f"passage number {i} text", chunk_index=0)
    for i in range(1, 13)
]


def claim(text: str, source: int) -> Claim:
    chunk = CHUNKS[source - 1]
    cite = Citation(chunk_id=chunk.id, document_id=chunk.document_id, quote=chunk.text)
    return Claim(text=text, citations=[cite])


def verdicts(*values: str) -> str:
    rows = [{"claim": i, "verdict": v} for i, v in enumerate(values, start=1)]
    return json.dumps({"verdicts": rows})


def draft(source: int | None, *missing: str) -> str:
    quote = {"source": source, "quote": f"passage number {source} text"}
    claims = [{"text": f"Fact {source}.", "citations": [quote]}] if source else []
    return json.dumps({"claims": claims, "missing": missing})


# --- verifier -----------------------------------------------------------------------------------


async def test_unsupported_claims_are_dropped_and_become_missing() -> None:
    answer = build_answer(QUERY, [claim("A.", 1), claim("B.", 2), claim("C.", 3)], CHUNKS, ["m"])
    llm = FakeLLM([verdicts("supported", "contradicted", "not_enough_info")])
    result = await ClaimVerifier(llm).verify(QUERY, answer, CHUNKS)
    assert result.text == "A. [1]"
    assert result.claims[0].verdict is SupportVerdict.SUPPORTED
    assert result.missing == ["m", "B.", "C."]


async def test_verifier_sees_only_cited_passages_with_their_original_numbers() -> None:
    llm = FakeLLM([verdicts("supported")])
    await ClaimVerifier(llm).verify(QUERY, build_answer(QUERY, [claim("C.", 3)], CHUNKS), CHUNKS)
    prompt = llm.calls[0].messages[-1].content
    assert "[3] d3\npassage number 3 text" in prompt
    assert "passage number 1" not in prompt
    assert prompt.endswith("1. C. (cites [3])")


async def test_abstains_when_every_claim_is_rejected() -> None:
    answer = build_answer(QUERY, [claim("A.", 1)], CHUNKS)
    result = await ClaimVerifier(FakeLLM([verdicts("contradicted")])).verify(QUERY, answer, CHUNKS)
    assert result.abstained
    assert result.missing == ["A."]


@pytest.mark.parametrize("response", ["not json", verdicts(), verdicts("maybe")])
async def test_unusable_verdict_keeps_the_claim_unchecked(response: str) -> None:
    answer = build_answer(QUERY, [claim("A.", 1)], CHUNKS)
    result = await ClaimVerifier(FakeLLM([response])).verify(QUERY, answer, CHUNKS)
    assert [c.verdict for c in result.claims] == [None]


async def test_nothing_to_verify_means_no_llm_call() -> None:
    llm = FakeLLM()
    await ClaimVerifier(llm).verify(QUERY, build_answer(QUERY, [], CHUNKS), CHUNKS)
    assert llm.calls == []


# --- retry loop ---------------------------------------------------------------------------------


class Search:
    """Ranks every chunk in a fixed order, except that "find N" puts chunk N first."""

    def __init__(self, size: int = len(CHUNKS)) -> None:
        self.queries: list[str] = []
        self.size = size

    def retrieve(self, query: str, k: int, filters: object = None) -> list[ScoredChunk]:
        self.queries.append(query)
        chunks = CHUNKS[: self.size]
        if query.startswith("find "):
            first = CHUNKS[int(query.split()[1]) - 1]
            chunks = [first] + [c for c in chunks if c is not first]
        return [
            ScoredChunk(chunk=c, score=1.0, source=RetrievalSource.RERANKED, rank=i)
            for i, c in enumerate(chunks[:k], start=1)
        ]


async def ask(
    search: Search, answers: list[str], checks: list[str] | None = None, retries: int = 2
) -> tuple[PipelineResult, FakeLLM]:
    scripts = {
        "query_analysis": iter(['{"intent": "factoid", "queries": ["Q?"]}']),
        "hyde": iter(["passage"]),
        "answer": iter(answers),
        "verify": iter(checks or [verdicts("supported")] * len(answers)),
    }
    llm = FakeLLM(lambda request: next(scripts[request.tag]))
    pipeline = RagPipeline(search, llm, top_k=2, max_retries=retries, retry_k=1)
    return await pipeline.answer("Q?"), llm


async def test_complete_answer_is_not_retried() -> None:
    search = Search()
    result, llm = await ask(search, [draft(1)])
    assert result.retries == 0
    assert search.queries == ["Q?", "passage"]
    assert [c.tag for c in llm.calls] == ["query_analysis", "hyde", "answer", "verify"]


async def test_missing_information_is_searched_for_and_added_to_the_sources() -> None:
    search = Search()
    result, _ = await ask(search, [draft(1, "find 9"), draft(1)])
    assert search.queries[2:] == ["find 9"]
    assert [h.chunk.id for h in result.hits] == ["c1", "c2", "c9"]  # old sources keep their place
    assert result.retries == 1


async def test_rejected_claim_triggers_a_search_for_it() -> None:
    search = Search()
    checks = [verdicts("contradicted"), verdicts("supported")]
    result, _ = await ask(search, [draft(1), draft(2)], checks)
    assert search.queries[2:] == ["Fact 1."]
    assert result.answer.text == "Fact 2. [2]"


async def test_retries_are_limited() -> None:
    result, _ = await ask(Search(), [draft(1, "find 9"), draft(1, "find 8"), draft(1, "find 7")])
    assert result.retries == 2
    assert result.answer.missing == ["find 7"]


async def test_stops_when_the_search_finds_nothing_new() -> None:
    result, _ = await ask(Search(size=2), [draft(1, "more")])
    assert result.retries == 0
    assert not result.answer.abstained


async def test_partial_answer_survives_a_failed_retry() -> None:
    result, _ = await ask(Search(), [draft(1, "find 9"), "not json"])
    assert result.answer.text == "Fact 1. [1]"


# --- evaluation search cache --------------------------------------------------------------------


def test_cached_searches_survive_a_restart(tmp_path: Path) -> None:
    base, cfg = Search(), RetrievalSettings(candidates=5)
    first = CachedRetriever(base, cfg, CHUNKS, tmp_path)
    expected = first.retrieve("find 4", 3)
    again = CachedRetriever(base, cfg, CHUNKS, tmp_path)
    assert again.retrieve("find 4", 3) == expected
    assert base.queries == ["find 4"]
    assert again.search_ms(["find 4", "find 4"]) == first.search_ms(["find 4"])
    with pytest.raises(ValueError, match="candidates"):
        again.retrieve("find 4", 6)
    other = CachedRetriever(base, cfg.model_copy(update={"rrf_k": 1}), CHUNKS, tmp_path)
    assert other.path != again.path
