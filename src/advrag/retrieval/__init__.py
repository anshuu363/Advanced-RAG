"""Hybrid retrieval: dense (Qdrant) + sparse (BM25), fused with RRF; cross-encoder reranking."""

from __future__ import annotations

from collections.abc import Sequence

from advrag.config import RetrievalSettings
from advrag.core.interfaces import Retriever
from advrag.core.models import Chunk
from advrag.retrieval.encoders import CrossEncoderReranker, FastEmbedEmbedder
from advrag.retrieval.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankedRetriever,
)
from advrag.retrieval.vector_store import QdrantStore


def open_store(cfg: RetrievalSettings) -> QdrantStore:
    return QdrantStore(cfg.collection, url=cfg.qdrant_url, path=cfg.qdrant_path)


def build_retriever(
    cfg: RetrievalSettings, chunks: Sequence[Chunk], store: QdrantStore | None = None
) -> Retriever:
    """Compose the retriever described by config: ``mode`` picks the first stage, and a
    configured ``reranker_model`` wraps it with a cross-encoder."""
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
        reranker = CrossEncoderReranker(cfg.reranker_model)
        retriever = RerankedRetriever(retriever, reranker, candidates=cfg.candidates)
    return retriever


__all__ = ["build_retriever", "open_store"]
