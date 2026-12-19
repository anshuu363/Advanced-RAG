"""Chunking strategies: split a Document into retrievable Chunks.

Two strategies, compared in the evaluation phases:

* ``FixedSizeChunker`` (baseline): a sliding window of N words with overlap. Ignores structure,
  so a chunk can start mid-sentence and mix the end of one section with the start of the next.
* ``StructureChunker``: never crosses a section boundary, packs whole elements (paragraphs,
  list items, tables) up to a word budget, splits oversized elements at sentence or table-row
  boundaries, and prefixes each chunk with "Document title > Section > Subsection". That header
  gives the embedding model and the LLM the context an isolated passage lacks (a paragraph that
  says "this method" is much easier to match when it is known to sit under "3.2 HyDE").

Sizes are measured in words (~1.3 tokens each for English). 200 words is ~260 tokens, well
inside the 512-token input limit of typical embedding models.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import groupby

from advrag.core.models import Chunk, Document, Element, ElementType, SourceSpan
from advrag.core.registry import CHUNKERS

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


def _page_span(elements: Sequence[Element]) -> SourceSpan | None:
    pages = [
        p for e in elements if e.span for p in (e.span.page_start, e.span.page_end) if p is not None
    ]
    return SourceSpan(page_start=min(pages), page_end=max(pages)) if pages else None


def _make_chunk(doc: Document, index: int, text: str, elements: Sequence[Element]) -> Chunk:
    return Chunk(
        id=Chunk.make_id(doc.id, index, text),
        document_id=doc.id,
        text=text,
        chunk_index=index,
        section_path=elements[0].section_path,
        span=_page_span(elements),
        word_count=len(text.split()),
        metadata={
            "title": doc.title,
            "source": doc.source_uri,
            "sections_spanned": len({e.section_path for e in elements}),
        },
    )


@CHUNKERS.register("fixed")
class FixedSizeChunker:
    def __init__(self, chunk_words: int = 200, overlap_words: int = 40) -> None:
        if not 0 <= overlap_words < chunk_words:
            raise ValueError("need 0 <= overlap_words < chunk_words")
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words

    def chunk(self, document: Document) -> list[Chunk]:
        words: list[str] = []
        owner: list[int] = []  # index of the element each word came from (for provenance)
        for i, element in enumerate(document.elements):
            for word in element.text.split():
                words.append(word)
                owner.append(i)

        chunks: list[Chunk] = []
        start = 0
        while start < len(words):
            end = min(start + self.chunk_words, len(words))
            elements = [document.elements[i] for i in sorted(set(owner[start:end]))]
            chunks.append(_make_chunk(document, len(chunks), " ".join(words[start:end]), elements))
            if end == len(words):
                break
            start = end - self.overlap_words
        return chunks


@CHUNKERS.register("structure")
class StructureChunker:
    def __init__(
        self, max_words: int = 200, min_words: int = 30, add_context_header: bool = True
    ) -> None:
        if not 0 < min_words < max_words:
            raise ValueError("need 0 < min_words < max_words")
        self.max_words = max_words
        self.min_words = min_words
        self.add_context_header = add_context_header

    def chunk(self, document: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for section_path, group in groupby(document.elements, key=lambda e: e.section_path):
            pieces: list[tuple[str, Element]] = []
            for element in group:
                if self.add_context_header and element.type in (
                    ElementType.TITLE,
                    ElementType.HEADING,
                ):
                    continue  # already represented in the header line
                pieces += [(text, element) for text in self._split(element)]

            header = " > ".join((document.title, *section_path))
            for packed in self._pack(pieces):
                body = "\n\n".join(text for text, _ in packed)
                text = f"{header}\n\n{body}" if self.add_context_header else body
                chunks.append(_make_chunk(document, len(chunks), text, [e for _, e in packed]))
        return chunks

    def _split(self, element: Element) -> list[str]:
        """Split an element that exceeds the budget; most elements come back unchanged."""
        if len(element.text.split()) <= self.max_words:
            return [element.text]
        if element.type == ElementType.TABLE:
            # Split by rows, repeating the header row so every piece is a readable table.
            header, *rows = element.text.split("\n")
            if rows and set(rows[0].replace("|", "").strip()) <= {"-", ":", " "}:
                header, rows = f"{header}\n{rows[0]}", rows[1:]
            units = rows
            prefix = header + "\n"
        else:
            units = [s for s in _SENTENCE_BOUNDARY.split(element.text) if s]
            prefix = ""

        pieces: list[str] = []
        current: list[str] = []
        for unit in units:
            for part in self._hard_split(unit):
                if current and len(" ".join([prefix, *current, part]).split()) > self.max_words:
                    pieces.append(prefix + ("\n" if prefix else " ").join(current))
                    current = []
                current.append(part)
        if current:
            pieces.append(prefix + ("\n" if prefix else " ").join(current))
        return pieces

    def _hard_split(self, text: str) -> list[str]:
        """Last resort for a single sentence longer than the budget: cut by words."""
        words = text.split()
        if len(words) <= self.max_words:
            return [text]
        return [
            " ".join(words[i : i + self.max_words]) for i in range(0, len(words), self.max_words)
        ]

    def _pack(self, pieces: list[tuple[str, Element]]) -> list[list[tuple[str, Element]]]:
        """Greedily group consecutive pieces up to max_words; fold a tiny tail into the previous."""
        groups: list[list[tuple[str, Element]]] = []
        current: list[tuple[str, Element]] = []
        size = 0
        for text, element in pieces:
            n = len(text.split())
            if current and size + n > self.max_words:
                groups.append(current)
                current, size = [], 0
            current.append((text, element))
            size += n
        if current:
            if groups and size < self.min_words:
                groups[-1].extend(current)
            else:
                groups.append(current)
        return groups
