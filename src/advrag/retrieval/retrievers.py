"""First-stage retrievers, rank fusion and reranking.

* :class:`DenseRetriever`  - semantic similarity of embeddings (finds paraphrases).
* :class:`BM25Retriever`   - lexical term matching (finds exact names, acronyms, numbers).
* :class:`HybridRetriever` - runs several retrievers and merges them with Reciprocal Rank Fusion.
* :class:`MultiQueryRetriever` - searches once per query (sub-queries, HyDE passage) and fuses.
* :class:`RerankedRetriever` - re-orders any retriever's top candidates with a cross-encoder.

All of them satisfy the same ``Retriever`` protocol, so they nest freely and ablations
(dense vs. sparse vs. hybrid, with or without reranking) only change how they are composed.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from py_rust_stemmers import SnowballStemmer

from advrag.core.interfaces import Embedder, Filters, Reranker, Retriever, VectorStore
from advrag.core.models import Chunk, RetrievalSource, ScoredChunk

# --------------------------------------------------------------------------------------------
# Dense
# --------------------------------------------------------------------------------------------


class DenseRetriever:
    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[ScoredChunk]:
        return self.store.search(self.embedder.embed_query(query), k, filters)


# --------------------------------------------------------------------------------------------
# Sparse (BM25)
# --------------------------------------------------------------------------------------------

_STOPWORD_LIST = (
    "a an and are as at be but by can do does for from has have how if in into is it its of on "
    "or our than that the their them then there these they this to was we were what when where "
    "which who why will with you"
)
_STOPWORDS = frozenset(_STOPWORD_LIST.split())
_STEMMER = SnowballStemmer("english")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric words, stopwords removed, stemmed ("retrieving" -> "retriev")."""
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS]
    return [str(w) for w in _STEMMER.stem_words(words)]


def _field(chunk: Chunk, key: str) -> Any:
    """Look up a filter key: a chunk field ("document_id") or a dotted path ("metadata.title")."""
    value: Any = chunk.model_dump()
    for part in key.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


class BM25Retriever:
    """Okapi BM25 over an in-memory inverted index (term -> [(chunk, term frequency)]).

    score(q, d) = sum over query terms t of  idf(t) * tf * (k1 + 1) / (tf + k1 * norm(d)),
    norm(d) = 1 - b + b * len(d) / mean chunk length.

    k1 caps how much repeating a term helps; b normalises for chunk length. idf uses Lucene's
    always-positive form log(1 + (N - n + 0.5) / (n + 0.5)), so even common terms count a little.
    The index is rebuilt from the chunks at start-up (well under a second for thousands of
    chunks), so there is nothing to persist or keep in sync with the vector store.
    """

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("BM25Retriever needs at least one chunk")
        self.chunks = list(chunks)
        self.k1 = k1
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(len(self.chunks), dtype=np.float64)
        for i, chunk in enumerate(self.chunks):
            terms = tokenize(chunk.text)
            lengths[i] = len(terms)
            for term, tf in Counter(terms).items():
                self._postings[term].append((i, tf))
        n = len(self.chunks)
        self._idf = {
            t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self._postings.items()
        }
        self._length_norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1.0))

    def scores(self, query: str) -> NDArray[np.float64]:
        scores = np.zeros(len(self.chunks), dtype=np.float64)
        for term in tokenize(query):
            for i, tf in self._postings.get(term, ()):
                scores[i] += self._idf[term] * tf * (self.k1 + 1) / (tf + self._length_norm[i])
        return scores

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[ScoredChunk]:
        scores = self.scores(query)
        results: list[ScoredChunk] = []
        for i in np.argsort(-scores, kind="stable"):
            if scores[i] <= 0 or len(results) == k:
                break  # sorted, so no later chunk shares a query term
            chunk = self.chunks[i]
            if filters and any(_field(chunk, key) != v for key, v in filters.items()):
                continue
            results.append(
                ScoredChunk(
                    chunk=chunk,
                    score=float(scores[i]),
                    source=RetrievalSource.SPARSE,
                    rank=len(results) + 1,
                )
            )
        return results


# --------------------------------------------------------------------------------------------
# Fusion and reranking
# --------------------------------------------------------------------------------------------


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[ScoredChunk]], k: int = 60
) -> list[ScoredChunk]:
    """Merge ranked lists: score(chunk) = sum over lists of 1 / (k + rank in that list).

    Only ranks are used, never raw scores, because BM25 scores and cosine similarities live on
    unrelated scales. k = 60 (from the original RRF paper) damps the influence of the very top
    ranks so that a chunk ranked well by both retrievers beats one ranked first by only one.
    """
    fused: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for item in ranking:
            fused[item.chunk.id] = fused.get(item.chunk.id, 0.0) + 1.0 / (k + item.rank)
            chunks.setdefault(item.chunk.id, item.chunk)
    ordered = sorted(fused, key=fused.__getitem__, reverse=True)  # stable: ties keep list order
    return [
        ScoredChunk(chunk=chunks[cid], score=fused[cid], source=RetrievalSource.HYBRID, rank=i)
        for i, cid in enumerate(ordered, start=1)
    ]


class HybridRetriever:
    def __init__(
        self, retrievers: Sequence[Retriever], candidates: int = 30, rrf_k: int = 60
    ) -> None:
        self.retrievers = list(retrievers)
        self.candidates = candidates
        self.rrf_k = rrf_k

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[ScoredChunk]:
        depth = max(k, self.candidates)
        rankings = [r.retrieve(query, depth, filters) for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, self.rrf_k)[:k]


class MultiQueryRetriever:
    """Expands a question into several search queries, runs each, and fuses them with RRF.

    ``expand`` maps the question to the queries to run (e.g. the question plus its sub-queries
    from query analysis). An empty expansion means "retrieve nothing" (out-of-scope question).
    """

    def __init__(
        self,
        base: Retriever,
        expand: Callable[[str], Sequence[str]],
        candidates: int = 30,
        rrf_k: int = 60,
    ) -> None:
        self.base = base
        self.expand = expand
        self.candidates = candidates
        self.rrf_k = rrf_k

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[ScoredChunk]:
        queries = list(dict.fromkeys(self.expand(query)))  # de-duplicated, order kept
        if len(queries) <= 1:
            return self.base.retrieve(queries[0], k, filters) if queries else []
        depth = max(k, self.candidates)
        rankings = [self.base.retrieve(q, depth, filters) for q in queries]
        return reciprocal_rank_fusion(rankings, self.rrf_k)[:k]


class RerankedRetriever:
    """Re-orders the first ``depth`` results of ``base``. Results below that keep their order and
    follow the reranked ones, so asking for more than ``depth`` still works."""

    def __init__(self, base: Retriever, reranker: Reranker, depth: int = 30) -> None:
        self.base = base
        self.reranker = reranker
        self.depth = depth

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[ScoredChunk]:
        candidates = self.base.retrieve(query, max(k, self.depth), filters)
        reranked = self.reranker.rerank(query, candidates[: self.depth], self.depth)
        return (reranked + candidates[self.depth :])[:k]  # tail ranks are already right
