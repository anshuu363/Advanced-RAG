"""Document parsers: turn PDF, DOCX, HTML, Markdown and text files into structured Documents.

Every parser emits the same thing: an ordered list of Elements (title, heading, paragraph,
list item, table, code), each tagged with the headings it sits under ("section path") and, for
PDFs, its page number. A shared ``_Builder`` tracks the heading stack, so section paths are
computed in one place whatever the format.

PDFs are the hard case: they store positioned characters, not structure. Instead of hand-written
font-size heuristics (tried first: they misread titles, merged words and missed headings on real
papers), PDFs are converted page by page to Markdown with PyMuPDF4LLM, whose layout model
detects headings, tables, reading order and running headers/footers. The same Markdown parser
then builds the elements, so PDF and Markdown share one code path.

All formats skip the References/Bibliography section by default: it is noise for retrieval.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

import docx
import pymupdf
import pymupdf4llm
from bs4 import BeautifulSoup, Tag
from docx.table import Table as DocxTable

from advrag.core.errors import AdvRagError
from advrag.core.models import Document, DocumentType, Element, ElementType, SourceSpan, stable_id


class ParseError(AdvRagError):
    """A file could not be parsed (unsupported format or no extractable text)."""


_REFERENCES = re.compile(r"^((\d+|[A-Z])\.?\s+)?(references|bibliography)$", re.IGNORECASE)


class _Builder:
    """Collects elements in reading order; assigns section paths and ids; skips References."""

    def __init__(
        self, path: Path, data: bytes, doc_type: DocumentType, skip_references: bool = True
    ) -> None:
        self.source_uri = path.name
        self.doc_type = doc_type
        self.fallback_title = path.stem
        self.doc_id = Document.make_id(path.name, hashlib.sha256(data).hexdigest())
        self.skip_references = skip_references
        self.elements: list[Element] = []
        self.title: str | None = None
        self.headings: list[tuple[int, str]] = []  # open headings as (level, text)
        self._skip_level: int | None = None  # set while inside a References section

    def add(self, kind: ElementType, text: str, *, level: int = 1, page: int | None = None) -> None:
        verbatim = kind in (ElementType.TABLE, ElementType.CODE)
        text = text.strip() if verbatim else " ".join(text.split())
        if not text:
            return
        if kind == ElementType.HEADING:
            if self._skip_level is not None and level <= self._skip_level:
                self._skip_level = None  # a same-or-higher-level heading ends References
            if self.skip_references and _REFERENCES.match(text):
                self._skip_level = level
                return
        if self._skip_level is not None:
            return
        if kind == ElementType.TITLE:
            self.title = self.title or text
        elif kind == ElementType.HEADING:
            while self.headings and self.headings[-1][0] >= level:
                self.headings.pop()  # close sections at the same or a deeper level
            self.headings.append((level, text))
        self.elements.append(
            Element(
                id=stable_id(self.doc_id, str(len(self.elements))),
                type=kind,
                text=text,
                section_path=tuple(text for _, text in self.headings),
                span=SourceSpan(page_start=page, page_end=page) if page else None,
            )
        )

    def build(self, metadata: dict[str, Any] | None = None) -> Document:
        if not self.elements:
            raise ParseError(f"No text could be extracted from {self.source_uri}")
        return Document(
            id=self.doc_id,
            source_uri=self.source_uri,
            title=self.title or self.fallback_title,
            doc_type=self.doc_type,
            elements=tuple(self.elements),
            metadata=metadata or {},
        )


def rows_to_markdown(rows: list[list[str]]) -> str:
    rows = [[" ".join(cell.split()).replace("|", "\\|") for cell in row] for row in rows if row]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- Markdown (+ PDF)

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_MD_LIST_ITEM = re.compile(r"^\s*([-*+]|\d+[.)])\s+(.*)")


def _strip_inline(text: str) -> str:
    """Remove inline Markdown/HTML formatting, keeping the words."""
    text = text.replace("<br>", " ")
    text = re.sub(r"<[^>]+>", "", text)  # <sup>, <u>, ...
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # [text](url) -> text
    text = text.replace("**", "")
    return re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text)  # _italic_ (not snake_case)


def _looks_like_heading(text: str) -> bool:
    """Reject false headings from PDF layout detection: long run-in text, lowercase starts, or
    a line cut mid-word ("... not necessarily bet-")."""
    first_alpha = next((c for c in text if c.isalpha()), "")
    return len(text.split()) <= 15 and not first_alpha.islower() and not text.endswith("-")


def _add_markdown(builder: _Builder, markdown: str, page: int | None = None) -> None:
    lines = markdown.splitlines()
    paragraph: list[str] = []

    def flush() -> None:
        builder.add(ElementType.PARAGRAPH, _strip_inline(" ".join(paragraph)), page=page)
        paragraph.clear()

    i = 0
    while i < len(lines):
        line = re.sub(r"^\s*>\s?", "", lines[i])  # blockquote marker
        if line.strip().startswith("```"):
            flush()
            end = next(
                (j for j in range(i + 1, len(lines)) if lines[j].strip().startswith("```")),
                len(lines),
            )
            builder.add(ElementType.CODE, "\n".join(lines[i + 1 : end]), page=page)
            i = end + 1
            continue
        if line.lstrip().startswith("|"):
            flush()
            table = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                table.append(_strip_inline(lines[i].strip()))
                i += 1
            builder.add(ElementType.TABLE, "\n".join(table), page=page)
            continue
        heading = _MD_HEADING.match(line)
        if heading and _looks_like_heading(text := _strip_inline(heading.group(2))):
            flush()
            level = len(heading.group(1))
            # A leading level-1 heading is the document title, not a section.
            if level == 1 and builder.title is None and not builder.headings:
                builder.add(ElementType.TITLE, text, page=page)
            else:
                builder.add(ElementType.HEADING, text, level=level, page=page)
        elif heading:
            flush()
            paragraph.append(heading.group(2))
        elif item := _MD_LIST_ITEM.match(line):
            flush()
            builder.add(ElementType.LIST_ITEM, _strip_inline(item.group(2)), page=page)
        elif not line.strip():
            flush()
        else:
            paragraph.append(line)
        i += 1
    flush()


class MarkdownParser:
    """Parses Markdown; plain .txt files go through the same code (they are mostly paragraphs)."""

    def __init__(self, skip_references: bool = True) -> None:
        self.skip_references = skip_references

    def parse(self, path: Path) -> Document:
        data = path.read_bytes()
        doc_type = DocumentType.TEXT if path.suffix.lower() == ".txt" else DocumentType.MARKDOWN
        builder = _Builder(path, data, doc_type, self.skip_references)
        _add_markdown(builder, data.decode("utf-8", errors="replace"))
        return builder.build()


_PICTURE_TEXT = re.compile(r"<!-- Start of picture text -->.*?<!-- End of picture text -->", re.S)


class PdfParser:
    def __init__(self, skip_references: bool = True) -> None:
        self.skip_references = skip_references

    def parse(self, path: Path) -> Document:
        data = path.read_bytes()
        builder = _Builder(path, data, DocumentType.PDF, self.skip_references)
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            pages = pymupdf4llm.to_markdown(
                pdf, page_chunks=True, header=False, footer=False, use_ocr=False
            )
        for page_number, page in enumerate(pages, start=1):
            # Text recovered from inside figures is garbled (axis labels, diagram boxes): drop it.
            markdown = re.sub(r"<!--.*?-->", "", _PICTURE_TEXT.sub("", page["text"]), flags=re.S)
            _add_markdown(builder, markdown, page=page_number)
        return builder.build({"pages": len(pages)})


# ---------------------------------------------------------------------------- DOCX


class DocxParser:
    def __init__(self, skip_references: bool = True) -> None:
        self.skip_references = skip_references

    def parse(self, path: Path) -> Document:
        data = path.read_bytes()
        builder = _Builder(path, data, DocumentType.DOCX, self.skip_references)
        document = docx.Document(io.BytesIO(data))
        for block in document.iter_inner_content():
            if isinstance(block, DocxTable):
                rows = [[cell.text for cell in row.cells] for row in block.rows]
                builder.add(ElementType.TABLE, rows_to_markdown(rows))
                continue
            style = block.style.name if block.style is not None else ""
            if style == "Title":
                builder.add(ElementType.TITLE, block.text)
            elif m := re.match(r"Heading (\d)", style):
                builder.add(ElementType.HEADING, block.text, level=int(m.group(1)))
            elif style.startswith("List"):
                builder.add(ElementType.LIST_ITEM, block.text)
            else:
                builder.add(ElementType.PARAGRAPH, block.text)
        builder.title = document.core_properties.title or builder.title
        return builder.build()


# ---------------------------------------------------------------------------- HTML

_HTML_BLOCKS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "table", "blockquote"]
_HTML_NOISE = ["script", "style", "nav", "header", "footer", "aside", "noscript", "form"]


class HtmlParser:
    def __init__(self, skip_references: bool = True) -> None:
        self.skip_references = skip_references

    def parse(self, path: Path) -> Document:
        data = path.read_bytes()
        builder = _Builder(path, data, DocumentType.HTML, self.skip_references)
        soup = BeautifulSoup(data, "html.parser")
        for tag in soup(_HTML_NOISE):
            tag.decompose()
        if soup.title and soup.title.string:
            builder.title = soup.title.string.strip()

        for el in soup.find_all(_HTML_BLOCKS):
            if not isinstance(el, Tag) or el.find_parent(_HTML_BLOCKS):
                continue  # nested blocks are covered by their outermost block
            name = el.name
            if name[0] == "h" and name[1:].isdigit():
                builder.add(ElementType.HEADING, el.get_text(" "), level=int(name[1]))
            elif name == "li":
                builder.add(ElementType.LIST_ITEM, el.get_text(" "))
            elif name == "pre":
                builder.add(ElementType.CODE, el.get_text())
            elif name == "table":
                rows = [
                    [c.get_text(" ") for c in tr.find_all(["th", "td"])] for tr in el.find_all("tr")
                ]
                builder.add(ElementType.TABLE, rows_to_markdown(rows))
            else:
                builder.add(ElementType.PARAGRAPH, el.get_text(" "))

        if not builder.elements and soup.body:  # pages with text only in <div>s
            for text in soup.body.get_text("\n").split("\n\n"):
                builder.add(ElementType.PARAGRAPH, text)
        return builder.build()


# ---------------------------------------------------------------------------- dispatch

PARSERS_BY_EXTENSION: dict[str, PdfParser | DocxParser | HtmlParser | MarkdownParser] = {
    ".pdf": PdfParser(),
    ".docx": DocxParser(),
    ".html": HtmlParser(),
    ".htm": HtmlParser(),
    ".md": MarkdownParser(),
    ".markdown": MarkdownParser(),
    ".txt": MarkdownParser(),
}


def parse_file(path: Path) -> Document:
    parser = PARSERS_BY_EXTENSION.get(path.suffix.lower())
    if parser is None:
        supported = ", ".join(sorted(PARSERS_BY_EXTENSION))
        raise ParseError(
            f"Unsupported file type '{path.suffix}' ({path.name}). Supported: {supported}"
        )
    return parser.parse(path)
