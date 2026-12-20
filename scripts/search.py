"""Search the indexed corpus from the command line.

Usage:
    uv run python scripts/search.py "How does CRAG decide whether retrieval was useful?"
    uv run python scripts/search.py "ColBERT late interaction" --mode sparse --no-rerank
    uv run python scripts/search.py "What is RRF?" --compare   # all four set-ups side by side
"""

from __future__ import annotations

import argparse
import time

from advrag.config import load_settings
from advrag.core.models import ScoredChunk
from advrag.ingestion.pipeline import load_chunks
from advrag.retrieval import build_retriever, open_store


def describe(hit: ScoredChunk) -> str:
    chunk = hit.chunk
    where = " > ".join(chunk.section_path) or "(front matter)"
    pages = f"p.{chunk.span.page_start}" if chunk.span and chunk.span.page_start else ""
    return f"{hit.rank:>2}. [{hit.score:7.3f}] {chunk.metadata['title'][:45]} | {where} {pages}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--mode", choices=["dense", "sparse", "hybrid"])
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--compare", action="store_true", help="run all four set-ups")
    parser.add_argument("--text", action="store_true", help="print the chunk text too")
    args = parser.parse_args()

    base = load_settings().retrieval
    chunks = load_chunks(base.chunks_file)
    store = open_store(base)  # opened once: embedded Qdrant allows one client per folder
    if args.compare:
        setups = [("dense", None), ("sparse", None), ("hybrid", None)]
        setups.append(("hybrid", base.reranker_model))
    else:
        setups = [(args.mode or base.mode, None if args.no_rerank else base.reranker_model)]

    for mode, reranker in setups:
        cfg = base.model_copy(update={"mode": mode, "reranker_model": reranker})
        retriever = build_retriever(cfg, chunks, store)
        retriever.retrieve("warm-up", 1)  # load models so the timing below is per query
        start = time.perf_counter()
        hits = retriever.retrieve(args.query, args.k)
        ms = (time.perf_counter() - start) * 1000
        print(f"\n== {mode}{' + rerank' if reranker else ''} ({ms:.0f} ms) ==")
        for hit in hits:
            print(describe(hit))
            if args.text:
                print("    " + hit.chunk.text[:400].replace("\n", " ") + "\n")


if __name__ == "__main__":
    main()
