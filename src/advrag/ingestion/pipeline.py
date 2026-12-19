"""Ingestion entry points: parse a file or folder, chunk the documents, save/load as JSONL."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

from advrag.core.interfaces import Chunker
from advrag.core.models import Chunk, Document
from advrag.ingestion.parsers import PARSERS_BY_EXTENSION, parse_file

logger = logging.getLogger(__name__)


def load_documents(path: Path) -> tuple[list[Document], dict[str, str]]:
    """Parse one file or every supported file under a folder.

    Returns the parsed documents and a {file name: error} map for files that failed, so one bad
    file doesn't stop a whole ingestion run.
    """
    if path.is_file():
        files = [path]
    else:
        files = sorted(p for p in path.rglob("*") if p.suffix.lower() in PARSERS_BY_EXTENSION)
    documents: list[Document] = []
    failures: dict[str, str] = {}
    for file in files:
        try:
            documents.append(parse_file(file))
        except Exception as exc:  # report and continue: a corrupt file shouldn't stop the run
            logger.warning("Failed to parse %s: %s", file.name, exc)
            failures[file.name] = str(exc)
    return documents, failures


def chunk_documents(documents: Iterable[Document], chunker: Chunker) -> list[Chunk]:
    return [chunk for doc in documents for chunk in chunker.chunk(doc)]


def save_jsonl(items: Iterable[BaseModel], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]
