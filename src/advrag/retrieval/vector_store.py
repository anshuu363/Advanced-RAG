"""Dense vector index backed by Qdrant.

The same client runs in three modes with an identical API:
* ``url``  - a Qdrant server, e.g. ``docker run -p 6333:6333 qdrant/qdrant``;
* ``path`` - embedded in this process and persisted to a folder (the default: nothing to run);
* neither - in memory (tests).

Each point stores the full chunk as its payload, so a search returns complete chunks with their
provenance and no second lookup is needed. Point ids are the chunk's hex content hash read as a
64-bit integer, so re-indexing the same chunk overwrites it instead of duplicating it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from advrag.core.interfaces import Filters, Matrix, Vector
from advrag.core.models import Chunk, RetrievalSource, ScoredChunk

_BATCH = 256


def _to_filter(filters: Filters | None) -> Filter | None:
    """{"document_id": "abc", "metadata.title": "..."} -> all conditions must match."""
    if not filters:
        return None
    return Filter(
        must=[FieldCondition(key=k, match=MatchValue(value=v)) for k, v in filters.items()]
    )


class QdrantStore:
    def __init__(
        self, collection: str = "chunks", url: str | None = None, path: Path | None = None
    ) -> None:
        self.collection = collection
        if url:
            self.client = QdrantClient(url=url)
        elif path:
            self.client = QdrantClient(path=str(path))
        else:
            self.client = QdrantClient(location=":memory:")

    def upsert(self, chunks: Sequence[Chunk], embeddings: Matrix) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        if not chunks:
            return
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=VectorParams(size=embeddings.shape[1], distance=Distance.COSINE),
            )
        points = [
            PointStruct(id=int(c.id, 16), vector=v.tolist(), payload=c.model_dump(mode="json"))
            for c, v in zip(chunks, embeddings, strict=True)
        ]
        for start in range(0, len(points), _BATCH):
            self.client.upsert(self.collection, points[start : start + _BATCH])

    def search(
        self, query_vector: Vector, k: int, filters: Filters | None = None
    ) -> list[ScoredChunk]:
        if not self.client.collection_exists(self.collection):
            return []
        hits = self.client.query_points(
            self.collection,
            query=query_vector.tolist(),
            limit=k,
            query_filter=_to_filter(filters),
            with_payload=True,
        ).points
        return [
            ScoredChunk(
                chunk=Chunk.model_validate(hit.payload),
                score=hit.score,
                source=RetrievalSource.DENSE,
                rank=rank,
            )
            for rank, hit in enumerate(hits, start=1)
        ]

    def delete_document(self, document_id: str) -> None:
        if self.client.collection_exists(self.collection):
            selector = FilterSelector(filter=_to_filter({"document_id": document_id}))
            self.client.delete(self.collection, points_selector=selector)

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection).count

    def close(self) -> None:
        """Release the client (embedded mode locks its folder until closed)."""
        self.client.close()

    def clear(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
