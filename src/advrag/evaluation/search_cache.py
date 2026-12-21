"""On-disk cache of single searches, so evaluations do not repeat identical slow reranking.

Evaluation set-ups share most of their searches (every one searches the question itself), and
re-running an evaluation repeats all of them. The cache stores each query's ranking and how long
the real search took. Its file name is a hash of the retrieval settings and the chunks, so
changing either starts a new cache. It cannot see changes to retrieval *code*: delete
``data/processed/searches_*.jsonl`` after editing that.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

from advrag.config import RetrievalSettings
from advrag.core.interfaces import Filters, Retriever
from advrag.core.models import Chunk, RetrievalSource, ScoredChunk, stable_id


class CachedRetriever:
    def __init__(
        self, base: Retriever, cfg: RetrievalSettings, chunks: Sequence[Chunk], folder: Path
    ) -> None:
        self.base = base
        self.depth = cfg.candidates
        self._chunks = {c.id: c for c in chunks}
        settings = cfg.model_dump_json(exclude={"chunks_file", "qdrant_url", "qdrant_path"})
        self.path = folder / f"searches_{stable_id(settings, *self._chunks)}.jsonl"
        self._rows: dict[str, tuple[list[ScoredChunk], float]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self._rows[row["query"]] = (self._hits(row["hits"]), row["ms"])

    def _hits(self, rows: list[tuple[str, float, str]]) -> list[ScoredChunk]:
        return [
            ScoredChunk(chunk=self._chunks[i], score=s, source=RetrievalSource(src), rank=rank)
            for rank, (i, s, src) in enumerate(rows, start=1)
        ]

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[ScoredChunk]:
        if filters or k > self.depth:
            raise ValueError("the cache holds unfiltered searches of at most `candidates` results")
        if query not in self._rows:
            start = time.perf_counter()
            hits = self.base.retrieve(query, self.depth)
            ms = (time.perf_counter() - start) * 1000
            self._rows[query] = (hits, ms)
            row = {
                "query": query,
                "ms": ms,
                "hits": [(h.chunk.id, h.score, h.source) for h in hits],
            }
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        return self._rows[query][0][:k]

    def search_ms(self, queries: Sequence[str]) -> float:
        """Total time the given (already run) searches took when they were really executed."""
        return sum(self._rows[q][1] for q in dict.fromkeys(queries))
