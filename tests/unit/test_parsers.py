from pathlib import Path

import docx
import pymupdf
import pytest

from advrag.core.models import DocumentType, ElementType
from advrag.ingestion.parsers import ParseError, _strip_inline, parse_file


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def types_and_text(doc):  # type: ignore[no-untyped-def]
    return [(e.type, e.text) for e in doc.elements]


# ---------------------------------------------------------------- Markdown


MARKDOWN = """# My Paper

Intro paragraph that
wraps over two lines.

## 1 Method

- first point
- second point

### 1.1 Details

| a | b |
|---|---|
| 1 | 2 |

```
code block
```

## References

[1] Some cited paper.

## A Appendix

Appendix text.
"""


def test_markdown_structure_and_section_paths(tmp_path: Path) -> None:
    doc = parse_file(write(tmp_path, "paper.md", MARKDOWN))
    assert doc.title == "My Paper"
    assert doc.doc_type == DocumentType.MARKDOWN
    by_text = {e.text: e for e in doc.elements}

    assert by_text["My Paper"].type == ElementType.TITLE
    assert by_text["Intro paragraph that wraps over two lines."].section_path == ()
    assert by_text["first point"].type == ElementType.LIST_ITEM
    assert by_text["first point"].section_path == ("1 Method",)
    assert by_text["code block"].type == ElementType.CODE
    table = next(e for e in doc.elements if e.type == ElementType.TABLE)
    assert table.section_path == ("1 Method", "1.1 Details")
    assert table.text.startswith("| a | b |")


def test_references_are_skipped_until_next_section(tmp_path: Path) -> None:
    doc = parse_file(write(tmp_path, "paper.md", MARKDOWN))
    texts = [e.text for e in doc.elements]
    assert "References" not in texts
    assert "[1] Some cited paper." not in texts
    appendix = next(e for e in doc.elements if e.text == "Appendix text.")
    assert appendix.section_path == ("A Appendix",)  # appendix after References is kept


def test_false_headings_are_demoted_to_paragraphs(tmp_path: Path) -> None:
    md = "# Title\n\n## mitigate them.\n\n## Results are not necessarily bet-\n"
    doc = parse_file(write(tmp_path, "x.md", md))
    assert [e.type for e in doc.elements] == [ElementType.TITLE, *[ElementType.PARAGRAPH] * 2]


def test_strip_inline_formatting() -> None:
    text = "**Bold**<sup>1</sup> and _italic_ with [a link](http://x.y) and snake_case<br>end"
    assert _strip_inline(text) == "Bold1 and italic with a link and snake_case end"


def test_text_file_without_headings(tmp_path: Path) -> None:
    doc = parse_file(write(tmp_path, "notes.txt", "First para.\n\nSecond para.\n"))
    assert doc.doc_type == DocumentType.TEXT
    assert doc.title == "notes"  # falls back to the file name
    assert [e.text for e in doc.elements] == ["First para.", "Second para."]


# ---------------------------------------------------------------- HTML


def test_html_parsing_drops_noise_and_handles_nesting(tmp_path: Path) -> None:
    html = """<html><head><title>Page</title><script>var x=1;</script></head><body>
      <nav>Menu</nav>
      <h1>Guide</h1><p>Hello <b>world</b>.</p>
      <h2>Steps</h2><ul><li><p>Step one</p></li><li>Step two</li></ul>
      <table><tr><th>k</th><th>v</th></tr><tr><td>a</td><td>1</td></tr></table>
      <footer>Copyright</footer></body></html>"""
    doc = parse_file(write(tmp_path, "page.html", html))
    assert doc.title == "Page"
    assert types_and_text(doc)[:4] == [
        (ElementType.HEADING, "Guide"),
        (ElementType.PARAGRAPH, "Hello world ."),
        (ElementType.HEADING, "Steps"),
        (ElementType.LIST_ITEM, "Step one"),  # <p> inside <li> not duplicated
    ]
    all_text = " ".join(e.text for e in doc.elements)
    for noise in ("Menu", "Copyright", "var x"):
        assert noise not in all_text
    table = next(e for e in doc.elements if e.type == ElementType.TABLE)
    assert table.section_path == ("Guide", "Steps")
    assert table.text.splitlines()[2] == "| a | 1 |"


# ---------------------------------------------------------------- DOCX


def test_docx_headings_lists_and_tables(tmp_path: Path) -> None:
    d = docx.Document()
    d.add_heading("Report", level=0)  # Title style
    d.add_heading("Background", level=1)
    d.add_paragraph("Some context.")
    d.add_paragraph("An item", style="List Bullet")
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "x", "y"
    table.cell(1, 0).text, table.cell(1, 1).text = "1", "2"
    path = tmp_path / "report.docx"
    d.save(str(path))

    doc = parse_file(path)
    assert doc.title == "Report"
    assert types_and_text(doc)[1:4] == [
        (ElementType.HEADING, "Background"),
        (ElementType.PARAGRAPH, "Some context."),
        (ElementType.LIST_ITEM, "An item"),
    ]
    assert doc.elements[-1].type == ElementType.TABLE
    assert doc.elements[-1].section_path == ("Background",)


# ---------------------------------------------------------------- PDF


def test_pdf_structure_and_page_numbers(tmp_path: Path) -> None:
    body = " ".join(["Dense retrieval maps queries and passages into a shared space."] * 6)
    pdf = pymupdf.open()
    for heading in ["Retrieval Quality Matters", "Reranking Results"]:
        page = pdf.new_page()
        text = f"{heading}\n\n{body}\n\n{body}"
        page.insert_textbox(pymupdf.Rect(72, 150, 520, 700), text, fontsize=11)
    path = tmp_path / "doc.pdf"
    pdf.save(str(path))

    doc = parse_file(path)
    assert doc.doc_type == DocumentType.PDF
    assert doc.metadata["pages"] == 2
    assert doc.title == "Retrieval Quality Matters"
    heading = next(e for e in doc.elements if e.type == ElementType.HEADING)
    assert heading.text == "Reranking Results"
    assert heading.span is not None
    assert heading.span.page_start == 2
    paragraph_pages = {
        e.span.page_start for e in doc.elements if e.type == ElementType.PARAGRAPH and e.span
    }
    assert paragraph_pages == {1, 2}


# ---------------------------------------------------------------- errors and ids


def test_unsupported_extension(tmp_path: Path) -> None:
    with pytest.raises(ParseError, match="Unsupported"):
        parse_file(write(tmp_path, "data.csv", "a,b"))


def test_empty_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ParseError, match="No text"):
        parse_file(write(tmp_path, "empty.md", "\n\n"))


def test_ids_are_stable_across_parses(tmp_path: Path) -> None:
    path = write(tmp_path, "paper.md", MARKDOWN)
    first, second = parse_file(path), parse_file(path)
    assert first.id == second.id
    assert [e.id for e in first.elements] == [e.id for e in second.elements]
