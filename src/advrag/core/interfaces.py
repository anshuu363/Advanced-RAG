"""Component contracts.

Every swappable stage of the pipeline is defined here as a :class:`typing.Protocol`. Concrete
implementations are registered by name (see :mod:`advrag.core.registry`) and selected from
config, which is what makes ablation experiments a config change rather than a code change.

Why ``Protocol`` rather than ``abc.ABC``?
    Protocols use structural typing: a class satisfies the contract by having the right methods,
    without inheriting from anything. Adapters around third-party libraries stay decoupled from
    our hierarchy, and test fakes are trivial to write. mypy still checks conformance statically
    wherever an implementation is passed as the protocol type.

Sync vs async
    LLM calls are network-bound and the pipeline will issue several in parallel (sub-queries,
    per-claim verification), so :class:`LLMClient` is async. Parsing, chunking, embedding and
    reranking are CPU-bound local work, so they are sync; the async orchestrator runs them in a
    worker thread (``asyncio.to_thread``) when needed.

Interfaces for later stages (query analysis, evidence grading, verification) are added in the
phases that implement them, so that they are designed against real requirements.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from advrag.core.models import Chunk, Document, ScoredChunk
from advrag.llm.types import LLMRequest, LLMResponse

Vector = NDArray[np.float32]
"""A 1-D embedding vector."""
Matrix = NDArray[np.float32]
"""A 2-D array of embeddings, one row per text."""
Filters = dict[str, Any]
"""Metadata filters, e.g. {"document_id": "abc"}; interpretation is backend-specific."""


@runtime_checkable
class DocumentParser(Protocol):
    """Turns a file into a structured :class:`Document`."""

    def supports(self, path: Path) -> bool: ...

    def parse(self, path: Path) -> Document: ...


@runtime_checkable
class Chunker(Protocol):
    """Splits a document into retrievable chunks while preserving provenance."""

    def chunk(self, document: Document) -> list[Chunk]: ...


@runtime_checkable
class Embedder(Protocol):
    """Maps text to dense vectors.

    Queries and documents are embedded through separate methods because many retrieval models
    (E5, BGE) are asymmetric: they expect different instruction prefixes for each side.
    """

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> Matrix: ...

    def embed_query(self, text: str) -> Vector: ...


@runtime_checkable
class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], embeddings: Matrix) -> None: ...

    def search(
        self, query_vector: Vector, k: int, filters: Filters | None = None
    ) -> list[ScoredChunk]: ...

    def delete_document(self, document_id: str) -> None: ...


@runtime_checkable
class Retriever(Protocol):
    """Any first-stage retriever: dense, sparse (BM25) or a hybrid of several."""

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[ScoredChunk]: ...


@runtime_checkable
class Reranker(Protocol):
    """Second-stage scorer that re-orders a candidate list (e.g. a cross-encoder)."""

    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]: ...


@runtime_checkable
class LLMClient(Protocol):
    """A text-generation backend. Implementations must report token usage on every response."""

    @property
    def model(self) -> str: ...

    async def complete(self, request: LLMRequest) -> LLMResponse: ...
