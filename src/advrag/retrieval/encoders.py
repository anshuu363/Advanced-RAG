"""Local neural models: a bi-encoder for dense retrieval and a cross-encoder for reranking.

Both run through fastembed, which executes ONNX exports on the CPU with no PyTorch
dependency: a ~70 MB download per model, low memory, and fast enough on a laptop. Models are
downloaded on first use and loaded lazily, so importing this module is cheap.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

import numpy as np
from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource
from fastembed.rerank.cross_encoder import TextCrossEncoder

from advrag.core.interfaces import Matrix, Vector
from advrag.core.models import RetrievalSource, ScoredChunk

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class FastEmbedEmbedder:
    """Bi-encoder: queries and chunks are embedded independently, so chunk vectors are computed
    once at index time and a query costs one embedding plus a vector search.

    BGE models are asymmetric: they were trained with an instruction prefix on queries only.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = BGE_QUERY_PREFIX,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.batch_size = batch_size

    @cached_property
    def _model(self) -> TextEmbedding:
        return TextEmbedding(self.model_name)

    @property
    def dimension(self) -> int:
        return TextEmbedding.get_embedding_size(self.model_name)

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        vectors = self._model.embed(list(texts), batch_size=self.batch_size)
        return np.asarray(list(vectors), dtype=np.float32).reshape(len(texts), self.dimension)

    def embed_query(self, text: str) -> Vector:
        vector: Vector = self.embed_documents([self.query_prefix + text])[0]
        return vector


class CrossEncoderReranker:
    """Cross-encoder: reads the query and a chunk together in one forward pass, so it can model
    their interaction and is much more accurate than comparing two independent vectors. The price
    is one model call per (query, chunk) pair at query time, so it only re-orders the top
    candidates from the cheap first-stage retrievers.
    """

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        model_file: str = "onnx/model.onnx",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.model_file = model_file
        self.batch_size = batch_size

    @cached_property
    def _model(self) -> TextCrossEncoder:
        if self.model_file == "onnx/model.onnx":  # the export fastembed uses by default
            return TextCrossEncoder(self.model_name)
        name = f"{self.model_name}:{self.model_file}"
        if name not in {m["model"] for m in TextCrossEncoder.list_supported_models()}:
            TextCrossEncoder.add_custom_model(
                name, sources=ModelSource(hf=self.model_name), model_file=self.model_file
            )
        return TextCrossEncoder(name)

    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        texts = [c.chunk.text for c in candidates]
        scores = list(self._model.rerank(query, texts, batch_size=self.batch_size))
        ranked = sorted(zip(scores, candidates, strict=True), key=lambda p: p[0], reverse=True)
        return [
            ScoredChunk(chunk=c.chunk, score=float(s), source=RetrievalSource.RERANKED, rank=i)
            for i, (s, c) in enumerate(ranked[:top_k], start=1)
        ]
