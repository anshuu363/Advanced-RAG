"""Parse a folder of documents, chunk them, save JSONL, and print statistics.

Parsed documents are cached in data/processed/documents.jsonl, so trying another chunker does
not re-parse the PDFs (pass --reparse after changing the parser).

Usage:
    uv run python scripts/ingest.py --chunker structure
    uv run python scripts/ingest.py --chunker fixed
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections import Counter
from pathlib import Path

from advrag.core.models import Document
from advrag.core.registry import CHUNKERS
from advrag.ingestion import chunkers  # noqa: F401  (registers the chunkers)
from advrag.ingestion.pipeline import chunk_documents, load_documents, save_jsonl

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/arxiv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--chunker", choices=CHUNKERS.names(), default="structure")
    parser.add_argument("--size", type=int, default=200, help="chunk size in words")
    parser.add_argument("--reparse", action="store_true", help="ignore the parsed-document cache")
    args = parser.parse_args()

    cache = args.output_dir / "documents.jsonl"
    if cache.exists() and not args.reparse:
        documents = [Document.model_validate_json(line) for line in cache.open()]
        print(f"Loaded {len(documents)} parsed documents from cache")
    else:
        start = time.perf_counter()
        documents, failures = load_documents(args.input)
        print(f"Parsed {len(documents)} documents in {time.perf_counter() - start:.0f}s")
        for name, error in failures.items():
            print(f"  FAILED {name}: {error}")
        save_jsonl(documents, cache)

    size_arg = "chunk_words" if args.chunker == "fixed" else "max_words"
    chunker = CHUNKERS.create(args.chunker, **{size_arg: args.size})
    chunks = chunk_documents(documents, chunker)
    out = args.output_dir / f"chunks_{args.chunker}.jsonl"
    save_jsonl(chunks, out)

    elements = Counter(e.type.value for d in documents for e in d.elements)
    sizes = sorted(c.word_count for c in chunks)
    crossing = sum(c.metadata["sections_spanned"] > 1 for c in chunks)
    print(f"Elements: {dict(elements)}")
    print(f"Chunker '{args.chunker}' (size {args.size}): {len(chunks)} chunks -> {out.name}")
    print(
        f"  words/chunk: mean {statistics.mean(sizes):.0f}, median {statistics.median(sizes):.0f}, "
        f"p95 {sizes[int(0.95 * (len(sizes) - 1))]}, min {sizes[0]}, max {sizes[-1]}"
    )
    print(f"  chunks crossing a section boundary: {crossing} ({crossing / len(chunks):.0%})")
    with_pages = sum(c.span is not None for c in chunks)
    print(f"  chunks with page numbers: {with_pages / len(chunks):.0%}")


if __name__ == "__main__":
    main()
