"""Embed every chunk and (re)build the Qdrant collection used for dense retrieval.

BM25 needs no build step: it is rebuilt in memory from the same chunks file at start-up.

Usage:
    uv run python scripts/build_index.py
    ADVRAG_RETRIEVAL__CHUNKS_FILE=data/processed/chunks_fixed.jsonl \
        ADVRAG_RETRIEVAL__COLLECTION=chunks_fixed uv run python scripts/build_index.py
"""

from __future__ import annotations

import time

from advrag.config import load_settings
from advrag.ingestion.pipeline import load_chunks
from advrag.retrieval import open_store
from advrag.retrieval.encoders import FastEmbedEmbedder

BATCH = 128


def main() -> None:
    cfg = load_settings().retrieval
    chunks = load_chunks(cfg.chunks_file)
    embedder = FastEmbedEmbedder(cfg.embedding_model, query_prefix=cfg.query_prefix)
    store = open_store(cfg)
    store.clear()

    start = time.perf_counter()
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i : i + BATCH]
        store.upsert(batch, embedder.embed_documents([c.text for c in batch]))
        print(f"\r  embedded {min(i + BATCH, len(chunks))}/{len(chunks)}", end="", flush=True)
    elapsed = time.perf_counter() - start
    print(
        f"\nIndexed {store.count()} chunks from {cfg.chunks_file.name} into '{cfg.collection}' "
        f"({cfg.embedding_model}, dim {embedder.dimension}) in {elapsed:.0f}s "
        f"({len(chunks) / elapsed:.0f} chunks/s)"
    )


if __name__ == "__main__":
    main()
