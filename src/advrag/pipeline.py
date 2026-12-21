"""The question-answering pipeline: understand -> retrieve -> generate.

Search strategy, as measured in Phase 4: always search with the question and a HyDE passage, and
add the analyzer's sub-queries only for questions that need several pieces of evidence.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from advrag.core.interfaces import LLMClient, Retriever
from advrag.core.models import Answer, Query, QueryIntent, ScoredChunk
from advrag.generation.generator import AnswerGenerator, abstain
from advrag.observability.tracing import Tracer
from advrag.query.analyzer import HydeGenerator, QueryAnalyzer
from advrag.retrieval.retrievers import MultiQueryRetriever

DECOMPOSE = {QueryIntent.COMPARISON, QueryIntent.MULTI_HOP}


@dataclass(frozen=True)
class PipelineResult:
    answer: Answer
    hits: list[ScoredChunk]
    """The sources shown to the LLM, in order: marker [n] in the answer is hits[n - 1]."""
    tracer: Tracer


class RagPipeline:
    def __init__(self, retriever: Retriever, llm: LLMClient, top_k: int = 8) -> None:
        self.retriever = retriever
        self.analyzer = QueryAnalyzer(llm)
        self.hyde = HydeGenerator(llm)
        self.generator = AnswerGenerator(llm)
        self.top_k = top_k

    async def answer(self, question: str) -> PipelineResult:
        query, tracer = Query.from_text(question), Tracer()
        hits: list[ScoredChunk] = []
        with tracer.span("answer_question", question=question) as root:
            with tracer.span("analyze") as span:
                analysis = await self.analyzer.analyze(question)
                query.intent = analysis.intent
                span.set(intent=analysis.intent.value, queries=analysis.queries)

            if analysis.intent is QueryIntent.OUT_OF_SCOPE:
                answer = abstain(query)
            else:
                with tracer.span("hyde"):
                    passage = await self.hyde.passage(question)
                queries = [question, passage]
                if analysis.intent in DECOMPOSE:
                    queries += analysis.queries
                with tracer.span("retrieve", queries=queries) as span:
                    search = MultiQueryRetriever(self.retriever, lambda _: queries)
                    # Local models are CPU-bound; a thread keeps the event loop responsive.
                    hits = await asyncio.to_thread(search.retrieve, question, self.top_k)
                    span.set(chunk_ids=[h.chunk.id for h in hits])
                with tracer.span("generate"):
                    answer = await self.generator.generate(query, hits)

            answer.trace_id = tracer.trace_id
            root.set(abstained=answer.abstained, claims=len(answer.claims))
        return PipelineResult(answer=answer, hits=hits, tracer=tracer)
