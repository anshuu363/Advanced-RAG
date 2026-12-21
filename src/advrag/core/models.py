"""Core domain models shared by every component of the pipeline.

Design notes
------------
* Models are Pydantic v2 so they are validated at component boundaries and serialise to JSON
  for free (traces, caches, evaluation artefacts).
* Chunks and documents carry *provenance* (document id, section path, page/char span) from the
  moment they are created. Citations in the final answer are only as good as this metadata, so
  it is a first-class field rather than an optional ``metadata`` dict entry.
* IDs are deterministic content hashes (see :func:`stable_id`). Re-ingesting an unchanged file
  yields the same ids, which makes ingestion idempotent and lets evaluation sets refer to chunk
  ids across runs.
* Models that represent stored data (``Document``, ``Element``, ``Chunk``) are frozen: once
  created they must not be mutated by downstream components, which avoids a class of bugs where
  one stage silently alters data another stage relies on.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


def stable_id(*parts: str, length: int = 16) -> str:
    """Return a deterministic hex id derived from ``parts``.

    A unit-separator character joins the parts so that ``("ab", "c")`` and ``("a", "bc")``
    hash differently.
    """
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return digest[:length]


def normalize(text: str) -> str:
    """Lower-case and collapse whitespace, for comparing quotes with source text."""
    return " ".join(text.lower().split())


def utc_now() -> datetime:
    return datetime.now(UTC)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _Mutable(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------------------------


class DocumentType(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    HTML = "html"
    MARKDOWN = "markdown"
    TEXT = "text"


class ElementType(StrEnum):
    """Structural role of a piece of a document, as recovered by a parser."""

    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"
    CODE = "code"
    CAPTION = "caption"
    FOOTNOTE = "footnote"
    OTHER = "other"


class SourceSpan(_Frozen):
    """Where a piece of text lives in its original document (used for citations)."""

    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_order(self) -> SourceSpan:
        if self.page_start and self.page_end and self.page_end < self.page_start:
            raise ValueError("page_end must be >= page_start")
        if (
            self.char_start is not None
            and self.char_end is not None
            and self.char_end < self.char_start
        ):
            raise ValueError("char_end must be >= char_start")
        return self


class Element(_Frozen):
    """A structural unit of a parsed document (heading, paragraph, table, ...)."""

    id: str
    type: ElementType
    text: str
    section_path: tuple[str, ...] = ()
    """Headings enclosing this element, outermost first, e.g. ("3 Method", "3.2 Retrieval")."""
    span: SourceSpan | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Document(_Frozen):
    """A parsed source document: an ordered list of structural elements plus metadata."""

    id: str
    source_uri: str
    title: str
    doc_type: DocumentType
    elements: tuple[Element, ...]
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)

    @property
    def text(self) -> str:
        return "\n\n".join(e.text for e in self.elements)

    @staticmethod
    def make_id(source_uri: str, content: str) -> str:
        return stable_id(source_uri, content)


# --------------------------------------------------------------------------------------------
# Chunks and retrieval
# --------------------------------------------------------------------------------------------


class Chunk(_Frozen):
    """The unit of retrieval. Carries enough provenance to build a citation on its own."""

    id: str
    document_id: str
    text: str
    chunk_index: int = Field(ge=0)
    section_path: tuple[str, ...] = ()
    span: SourceSpan | None = None
    parent_id: str | None = None
    """For hierarchical (small-to-big) chunking: id of the larger chunk this one belongs to."""
    word_count: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @staticmethod
    def make_id(document_id: str, chunk_index: int, text: str) -> str:
        return stable_id(document_id, str(chunk_index), text)

    def contains(self, quote: str) -> bool:
        """Whether ``quote`` appears verbatim in this chunk (case and spacing ignored)."""
        return normalize(quote) in normalize(self.text)


class RetrievalSource(StrEnum):
    """Which retrieval stage produced a score (scores from different stages aren't comparable)."""

    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"
    RERANKED = "reranked"


class ScoredChunk(_Frozen):
    chunk: Chunk
    score: float
    source: RetrievalSource
    rank: int = Field(ge=1)


# --------------------------------------------------------------------------------------------
# Queries and answers
# --------------------------------------------------------------------------------------------


class QueryIntent(StrEnum):
    FACTOID = "factoid"
    MULTI_HOP = "multi_hop"
    COMPARISON = "comparison"
    SUMMARY = "summary"
    OUT_OF_SCOPE = "out_of_scope"


class Query(_Mutable):
    id: str
    text: str
    intent: QueryIntent | None = None
    sub_queries: list[Query] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_text(cls, text: str) -> Query:
        return cls(id=stable_id(text, utc_now().isoformat()), text=text)


class SupportVerdict(StrEnum):
    """Outcome of checking one claim against its evidence (NLI-style labels)."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ENOUGH_INFO = "not_enough_info"


class Citation(_Frozen):
    chunk_id: str
    document_id: str
    quote: str | None = None
    span: SourceSpan | None = None


class Claim(_Mutable):
    text: str
    citations: list[Citation] = Field(default_factory=list)
    verdict: SupportVerdict | None = None


class Answer(_Mutable):
    query_id: str
    text: str
    claims: list[Claim] = Field(default_factory=list)
    abstained: bool = False
    missing: list[str] = Field(default_factory=list)
    """What the answer still lacks, phrased as search queries (empty = complete)."""
    """True when the system declined to answer because the evidence was insufficient."""
    trace_id: str | None = None

    @property
    def citations(self) -> list[Citation]:
        seen: dict[str, Citation] = {}
        for claim in self.claims:
            for c in claim.citations:
                seen.setdefault(c.chunk_id, c)
        return list(seen.values())
