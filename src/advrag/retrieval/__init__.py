"""Hybrid retrieval: dense (Qdrant) + sparse (BM25), fused with RRF; cross-encoder reranking."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from advrag.config import RetrievalSettings
from advrag.core.interfaces import Retriever
from advrag.core.models import Chunk
from advrag.retrieval.encoders import CrossEncoderReranker, FastEmbedEmbedder
from advrag.retrieval.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    MultiQueryRetriever,
    RerankedRetriever,
)
from advrag.retrieval.vector_store import QdrantStore


def open_store(cfg: RetrievalSettings) -> QdrantStore:
    return QdrantStore(cfg.collection, url=cfg.qdrant_url, path=cfg.qdrant_path)


def build_retriever(
    cfg: RetrievalSettings,
    chunks: Sequence[Chunk],
    store: QdrantStore | None = None,
    expand: Callable[[str], Sequence[str]] | None = None,
) -> Retriever:
    """Compose the retriever described by config: ``mode`` picks the first stage, a configured
    ``reranker_model`` re-orders its candidates, and ``expand`` (query understanding) runs that
    whole pipeline once per search query and fuses the results.

    Reranking happens per search query, not once against the original question: measured in
    Phase 4, a cross-encoder scoring against a two-part question pushes down chunks that answer
    only one part, which undid the benefit of decomposition."""
    first_stage: list[Retriever] = []
    if cfg.mode in ("dense", "hybrid"):
        embedder = FastEmbedEmbedder(cfg.embedding_model, query_prefix=cfg.query_prefix)
        first_stage.append(DenseRetriever(embedder, store or open_store(cfg)))
    if cfg.mode in ("sparse", "hybrid"):
        first_stage.append(BM25Retriever(chunks))

    retriever: Retriever = (
        first_stage[0]
        if len(first_stage) == 1
        else HybridRetriever(first_stage, candidates=cfg.candidates, rrf_k=cfg.rrf_k)
    )
    if cfg.reranker_model:
        reranker = CrossEncoderReranker(cfg.reranker_model, cfg.reranker_file)
        retriever = RerankedRetriever(retriever, reranker, depth=cfg.rerank_depth)
    if expand is not None:
        retriever = MultiQueryRetriever(retriever, expand, cfg.candidates, cfg.rrf_k)
    return retriever


__all__ = ["build_retriever", "open_store"]
