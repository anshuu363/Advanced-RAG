"""The question-answering pipeline: understand -> retrieve -> generate -> verify, and try again
with new searches when the answer is incomplete.

First search: the question and a HyDE passage. With ``decompose=True``, the analyzer's sub-queries
are added for questions that need several pieces of evidence. That is off by default because it did
not find all the evidence more often than HyDE alone for any question type (AllFound@10, Phase 4).

Self-correction: whatever is missing from an answer (information the LLM did not find in the
sources, and claims the verifier rejected) becomes the queries of a follow-up search. The new
sources are added to the old ones and the answer is written again, at most ``max_retries`` times.
Complete answers skip all of this, so easy questions stay cheap.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from advrag.core.interfaces import LLMClient, Retriever
from advrag.core.models import Answer, Query, QueryIntent, ScoredChunk
from advrag.generation.generator import AnswerGenerator, abstain
from advrag.generation.verifier import ClaimVerifier
from advrag.observability.tracing import Tracer
from advrag.query.analyzer import HydeGenerator, QueryAnalysis, QueryAnalyzer
from advrag.retrieval.retrievers import MultiQueryRetriever

DECOMPOSE = {QueryIntent.COMPARISON, QueryIntent.MULTI_HOP}


@dataclass(frozen=True)
class PipelineResult:
    answer: Answer
    hits: list[ScoredChunk]
    """The sources shown to the LLM, in order: marker [n] in the answer is hits[n - 1]."""
    tracer: Tracer
    retries: int = 0


class RagPipeline:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient,
        top_k: int = 8,
        max_retries: int = 2,
        retry_k: int = 4,
        decompose: bool = False,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.analyzer = QueryAnalyzer(llm)
        self.hyde = HydeGenerator(llm)
        self.generator = AnswerGenerator(llm)
        self.verifier = ClaimVerifier(llm)
        self.top_k = top_k
        self.max_retries = max_retries
        self.decompose = decompose
        self.retry_k = retry_k
        """How many new sources a follow-up search may add."""

    async def answer(self, question: str) -> PipelineResult:
        query, tracer = Query.from_text(question), Tracer()
        hits: list[ScoredChunk] = []
        retries = 0
        with tracer.span("answer_question", question=question) as root:
            # Run together to save one LLM round trip. An out-of-scope question wastes the passage,
            # which costs far less than making every other question wait.
            analysis, passage = await asyncio.gather(
                self._analyze(question, tracer), self._hyde(question, tracer)
            )
            query.intent = analysis.intent

            if analysis.intent is QueryIntent.OUT_OF_SCOPE:
                answer = abstain(query)
            else:
                queries = [question, passage]
                if self.decompose and analysis.intent in DECOMPOSE:
                    queries += analysis.queries
                hits = await self._search(queries, self.top_k, tracer)
                answer = await self._write(query, hits, tracer)

                while answer.missing and retries < self.max_retries:
                    shown = {h.chunk.id for h in hits}
                    found = await self._search(answer.missing, len(hits) + self.retry_k, tracer)
                    new = [h for h in found if h.chunk.id not in shown][: self.retry_k]
                    if not new:
                        break
                    retries += 1
                    hits = hits + new  # appended, so existing [n] markers stay valid
                    revised = await self._write(query, hits, tracer)
                    if revised.abstained and not answer.abstained:
                        break  # a partial answer is better than none
                    answer = revised

            answer.trace_id = tracer.trace_id
            root.set(abstained=answer.abstained, claims=len(answer.claims), retries=retries)
        return PipelineResult(answer=answer, hits=hits, tracer=tracer, retries=retries)

    async def _analyze(self, question: str, tracer: Tracer) -> QueryAnalysis:
        with tracer.span("analyze") as span:
            analysis = await self.analyzer.analyze(question)
            span.set(intent=analysis.intent.value, queries=analysis.queries)
        return analysis

    async def _hyde(self, question: str, tracer: Tracer) -> str:
        with tracer.span("hyde"):
            return await self.hyde.passage(question)

    async def _search(self, queries: list[str], k: int, tracer: Tracer) -> list[ScoredChunk]:
        with tracer.span("retrieve", queries=queries) as span:
            search = MultiQueryRetriever(self.retriever, lambda _: queries)
            # Local models are CPU-bound; a thread keeps the event loop responsive.
            hits = await asyncio.to_thread(search.retrieve, queries[0], k)
            span.set(chunk_ids=[h.chunk.id for h in hits])
        return hits

    async def _write(self, query: Query, hits: list[ScoredChunk], tracer: Tracer) -> Answer:
        """One attempt: draft an answer, then drop the claims its sources don't support."""
        with tracer.span("generate") as span:
            draft = await self.generator.generate(query, hits)
            span.set(claims=len(draft.claims), missing=draft.missing)
        with tracer.span("verify") as span:
            answer = await self.verifier.verify(query, draft, [h.chunk for h in hits])
            span.set(dropped=len(draft.claims) - len(answer.claims))
        return answer
