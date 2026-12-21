"""Retrieval tests. Neural models are replaced by tiny fakes, so nothing is downloaded."""

from collections.abc import Sequence

import numpy as np
import pytest

from advrag.config import RetrievalSettings
from advrag.core.interfaces import Filters, Matrix, Vector
from advrag.core.models import Chunk, RetrievalSource, ScoredChunk, SourceSpan
from advrag.retrieval import build_retriever
from advrag.retrieval.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankedRetriever,
    reciprocal_rank_fusion,
    tokenize,
)
from advrag.retrieval.vector_store import QdrantStore

TEXTS = [
    "BM25 ranks documents by term frequency and inverse document frequency.",
    "Dense retrieval embeds queries and passages into the same vector space.",
    "Reciprocal rank fusion merges several ranked lists using only ranks.",
    "A cross-encoder reranker reads the query and passage together.",
]


def make_chunk(i: int, text: str, doc: str = "doc") -> Chunk:
    return Chunk(
        id=f"{i:016x}",
        document_id=doc,
        text=text,
        chunk_index=i,
        section_path=("Sec",),
        span=SourceSpan(page_start=i + 1, page_end=i + 1),
        metadata={"title": f"Paper {doc}"},
    )


@pytest.fixture
def chunks() -> list[Chunk]:
    return [make_chunk(i, t, doc="a" if i < 2 else "b") for i, t in enumerate(TEXTS)]


class BagOfWordsEmbedder:
    """Deterministic stand-in for a neural embedder: hashed bag of stemmed words."""

    dimension = 64

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                out[row, sum(map(ord, token)) % self.dimension] += 1.0
        return out

    def embed_query(self, text: str) -> Vector:
        return self.embed_documents([text])[0]


class ListRetriever:
    def __init__(self, items: list[Chunk]) -> None:
        self.items = items
        self.calls: list[int] = []

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[ScoredChunk]:
        self.calls.append(k)
        return [
            ScoredChunk(chunk=c, score=1.0, source=RetrievalSource.DENSE, rank=i)
            for i, c in enumerate(self.items[:k], start=1)
        ]


class ReverseReranker:
    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        return [
            ScoredChunk(chunk=c.chunk, score=0.0, source=RetrievalSource.RERANKED, rank=i)
            for i, c in enumerate(reversed(candidates[-top_k:]), start=1)
        ]


# --- BM25 ------------------------------------------------------------------------------------


def test_tokenize_lowercases_drops_stopwords_and_stems() -> None:
    assert tokenize("The Retrieving of Documents") == ["retriev", "document"]


def test_bm25_ranks_exact_term_match_first(chunks: list[Chunk]) -> None:
    hits = BM25Retriever(chunks).retrieve("cross-encoder reranker", k=2)
    assert hits[0].chunk.id == chunks[3].id
    assert hits[0].source is RetrievalSource.SPARSE
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))


def test_bm25_returns_nothing_without_shared_terms(chunks: list[Chunk]) -> None:
    assert BM25Retriever(chunks).retrieve("zebra giraffe", k=3) == []


def test_bm25_filters_and_respects_k(chunks: list[Chunk]) -> None:
    retriever = BM25Retriever(chunks)
    hits = retriever.retrieve("ranks documents lists", k=5, filters={"document_id": "b"})
    assert hits
    assert {h.chunk.document_id for h in hits} == {"b"}
    assert len(retriever.retrieve("ranks documents lists", k=1)) == 1
    nested = retriever.retrieve("ranks", k=5, filters={"metadata.title": "Paper a"})
    assert {h.chunk.document_id for h in nested} == {"a"}


def test_bm25_rejects_empty_corpus() -> None:
    with pytest.raises(ValueError, match="at least one chunk"):
        BM25Retriever([])


# --- Fusion ------------------------------------------------------------------------------------


def test_rrf_prefers_chunks_ranked_well_by_both_lists(chunks: list[Chunk]) -> None:
    a, b, c, _ = chunks
    first = ListRetriever([a, b, c]).retrieve("q", 3)  # b is 2nd here ...
    second = ListRetriever([c, b, a]).retrieve("q", 3)  # ... and 2nd here
    third = ListRetriever([b]).retrieve("q", 1)  # and 1st here
    fused = reciprocal_rank_fusion([first, second, third], k=60)
    assert fused[0].chunk.id == b.id
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 62 + 1 / 61)
    assert [f.rank for f in fused] == [1, 2, 3]
    assert all(f.source is RetrievalSource.HYBRID for f in fused)


def test_hybrid_fetches_candidates_from_each_retriever(chunks: list[Chunk]) -> None:
    dense, sparse = ListRetriever(chunks), ListRetriever(chunks[::-1])
    hits = HybridRetriever([dense, sparse], candidates=4).retrieve("q", k=2)
    assert len(hits) == 2
    assert dense.calls == sparse.calls == [4]


def test_reranked_retriever_reorders_the_candidates(chunks: list[Chunk]) -> None:
    base = ListRetriever(chunks)
    hits = RerankedRetriever(base, ReverseReranker(), depth=4).retrieve("q", k=2)
    assert base.calls == [4]
    assert [h.chunk.id for h in hits] == [chunks[3].id, chunks[2].id]
    assert hits[0].source is RetrievalSource.RERANKED


def test_results_below_the_rerank_depth_follow_in_their_old_order(chunks: list[Chunk]) -> None:
    hits = RerankedRetriever(ListRetriever(chunks), ReverseReranker(), depth=2).retrieve("q", k=4)
    assert [h.chunk.id for h in hits] == [chunks[i].id for i in (1, 0, 2, 3)]
    assert [h.rank for h in hits] == [1, 2, 3, 4]


# --- Qdrant (in-memory) -----------------------------------------------------------------------


def test_qdrant_round_trips_chunks_and_filters(chunks: list[Chunk]) -> None:
    store, embedder = QdrantStore(), BagOfWordsEmbedder()
    assert store.search(embedder.embed_query("x"), k=3) == []  # no collection yet
    store.upsert(chunks, embedder.embed_documents([c.text for c in chunks]))
    store.upsert(chunks, embedder.embed_documents([c.text for c in chunks]))  # idempotent
    assert store.count() == len(chunks)

    hits = DenseRetriever(embedder, store).retrieve("dense vector space", k=2)
    assert hits[0].chunk == chunks[1]  # payload restores the full chunk, provenance included
    assert hits[0].source is RetrievalSource.DENSE

    only_b = store.search(embedder.embed_query("ranks"), k=4, filters={"document_id": "b"})
    assert {h.chunk.document_id for h in only_b} == {"b"}

    store.delete_document("a")
    assert store.count() == 2


def test_qdrant_rejects_mismatched_lengths(chunks: list[Chunk]) -> None:
    with pytest.raises(ValueError, match="embeddings"):
        QdrantStore().upsert(chunks, np.zeros((1, 4), dtype=np.float32))


# --- Composition from config -----------------------------------------------------------------


def test_build_retriever_composes_from_config(chunks: list[Chunk]) -> None:
    sparse = build_retriever(RetrievalSettings(mode="sparse", reranker_model=None), chunks)
    assert isinstance(sparse, BM25Retriever)

    full = build_retriever(RetrievalSettings(mode="hybrid"), chunks, store=QdrantStore())
    assert isinstance(full, RerankedRetriever)  # models load lazily, so nothing downloads here
    assert isinstance(full.base, HybridRetriever)
    assert [type(r) for r in full.base.retrievers] == [DenseRetriever, BM25Retriever]
