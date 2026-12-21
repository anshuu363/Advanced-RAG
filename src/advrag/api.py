"""HTTP API over the pipeline.

* ``POST /ask``    - a cited, verified answer with its sources and the trace of every step.
* ``POST /search`` - only the retrieved passages (local and free, no LLM).
* ``GET /health``  - whether the service is up and which LLM it uses.

One process holds the models and the index, because embedded Qdrant allows one client per folder.
Any number of front ends can use it. Start it with ``make api``; docs are at ``/docs``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints

from advrag.config import load_settings
from advrag.core.errors import BudgetExceededError, NoRecordedResponseError
from advrag.core.models import Answer, ScoredChunk
from advrag.ingestion.pipeline import load_chunks
from advrag.llm.factory import build_llm
from advrag.pipeline import RagPipeline
from advrag.retrieval import build_retriever, open_store

Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)
]  # the upper limit also bounds what one request can cost


class QuestionRequest(BaseModel):
    question: Question


class Source(BaseModel):
    number: int
    """The [n] used in the answer."""
    chunk_id: str
    title: str
    section: str
    page: int | None
    text: str


class AskResponse(BaseModel):
    answer: Answer
    sources: list[Source]
    retries: int
    """How many follow-up searches were made because the answer was incomplete."""
    trace: list[dict[str, Any]]


class Health(BaseModel):
    status: str
    llm: str


def to_sources(hits: Sequence[ScoredChunk]) -> list[Source]:
    return [
        Source(
            number=i,
            chunk_id=h.chunk.id,
            title=str(h.chunk.metadata.get("title", h.chunk.document_id)),
            section=" > ".join(h.chunk.section_path),
            page=h.chunk.span.page_start if h.chunk.span else None,
            text=h.chunk.text,
        )
        for i, h in enumerate(hits, start=1)
    ]


def load_pipeline() -> RagPipeline:
    settings = load_settings()
    cfg = settings.retrieval
    retriever = build_retriever(cfg, load_chunks(cfg.chunks_file), open_store(cfg))
    retriever.retrieve("warm-up", 1)  # load the models now, not during the first question
    return RagPipeline(retriever, build_llm(settings))


def create_app(load: Callable[[], RagPipeline] = load_pipeline) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.pipeline = load()
        yield

    app = FastAPI(title="Advanced RAG", lifespan=lifespan)

    @app.exception_handler(NoRecordedResponseError)
    @app.exception_handler(BudgetExceededError)
    async def llm_unavailable(_: Request, exc: Exception) -> JSONResponse:
        reason = (
            "The LLM budget is used up."
            if isinstance(exc, BudgetExceededError)
            else "No LLM is connected, and this question has no recorded answer."
        )
        return JSONResponse(status_code=503, content={"detail": reason})

    @app.get("/health")
    async def health(request: Request) -> Health:
        return Health(status="ok", llm=request.app.state.pipeline.llm.model)

    @app.post("/ask")
    async def ask(body: QuestionRequest, request: Request) -> AskResponse:
        result = await request.app.state.pipeline.answer(body.question)
        return AskResponse(
            answer=result.answer,
            sources=to_sources(result.hits),
            retries=result.retries,
            trace=result.tracer.export(),
        )

    @app.post("/search")
    def search(body: QuestionRequest, request: Request) -> list[Source]:
        pipeline = request.app.state.pipeline  # a plain def runs in a worker thread
        return to_sources(pipeline.retriever.retrieve(body.question, pipeline.top_k))

    return app


app = create_app()
