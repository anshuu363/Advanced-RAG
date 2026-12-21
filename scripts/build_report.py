"""Build docs/Implementation_Report.pdf from the per-phase Markdown files in docs/report/.

Each phase's notes live in ``docs/report/phase-NN-*.md`` (readable on GitHub and easy to diff);
this script renders all of them, in order, into one PDF. It supports the Markdown subset used in
those files: headings (#, ##, ###), paragraphs, bullet and numbered lists, fenced code blocks,
pipe tables, **bold**, *italic* and `inline code`.

Usage:  uv run python scripts/build_report.py
"""

from __future__ import annotations

import html
import re
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    CondPageBreak,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.flowables import Flowable

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "docs" / "report"
OUTPUT = ROOT / "docs" / "Implementation_Report.pdf"

# The built-in PDF fonts only cover Latin-1; map common Unicode punctuation to safe equivalents.
_UNICODE_FALLBACKS = {
    chr(code): replacement
    for code, replacement in [
        (0x2192, "->"),  # rightwards arrow
        (0x2190, "<-"),
        (0x2194, "<->"),
        (0x2014, "--"),  # em dash
        (0x2013, "-"),  # en dash
        (0x2018, "'"),
        (0x2019, "'"),
        (0x201C, '"'),
        (0x201D, '"'),
        (0x2026, "..."),
        (0x2264, "<="),
        (0x2265, ">="),
        (0x2248, "~"),
        (0x00D7, "x"),  # multiplication sign
        (0x2713, "[x]"),
        (0x2705, "[done]"),
    ]
}

_styles = getSampleStyleSheet()
STYLES = {
    "title": ParagraphStyle(
        "T", parent=_styles["Title"], fontSize=26, leading=32, alignment=TA_CENTER
    ),
    "subtitle": ParagraphStyle(
        "ST",
        parent=_styles["Normal"],
        fontSize=12,
        leading=16,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#555555"),
    ),
    "h1": ParagraphStyle(
        "H1",
        parent=_styles["Heading1"],
        fontSize=18,
        leading=22,
        spaceBefore=6,
        spaceAfter=10,
        textColor=colors.HexColor("#1f3a5f"),
    ),
    "h2": ParagraphStyle(
        "H2",
        parent=_styles["Heading2"],
        fontSize=13.5,
        leading=17,
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#1f3a5f"),
    ),
    "h3": ParagraphStyle(
        "H3", parent=_styles["Heading3"], fontSize=11.5, leading=14, spaceBefore=8, spaceAfter=4
    ),
    "body": ParagraphStyle("B", parent=_styles["BodyText"], fontSize=10, leading=14, spaceAfter=6),
    "cell": ParagraphStyle("C", parent=_styles["BodyText"], fontSize=8.5, leading=11),
    "cell_head": ParagraphStyle(
        "CH", parent=_styles["BodyText"], fontSize=8.5, leading=11, fontName="Helvetica-Bold"
    ),
    "code": ParagraphStyle(
        "Code",
        parent=_styles["Code"],
        fontSize=8,
        leading=10,
        backColor=colors.HexColor("#f4f4f4"),
        borderPadding=6,
        leftIndent=6,
        rightIndent=6,
        spaceBefore=4,
        spaceAfter=8,
    ),
}
for _name in ("h1", "h2", "h3"):
    STYLES[_name].keepWithNext = 1  # never strand a heading at the bottom of a page


def ascii_safe(text: str) -> str:
    for src, dst in _UNICODE_FALLBACKS.items():
        text = text.replace(src, dst)
    return text


def inline(text: str) -> str:
    """Convert inline Markdown to ReportLab's mini-HTML."""
    text = html.escape(ascii_safe(text), quote=False)
    parts = re.split(r"(`[^`]+`)", text)  # protect code spans from bold/italic parsing
    out = []
    for part in parts:
        if part.startswith("`") and part.endswith("`") and len(part) > 1:
            out.append(f'<font face="Courier" color="#a0303a">{part[1:-1]}</font>')
        else:
            part = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", part)
            part = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", part)
            out.append(part)
    return "".join(out)


def make_table(rows: list[list[str]], width: float) -> Table:
    n_cols = len(rows[0])
    data = [
        [Paragraph(inline(c), STYLES["cell_head" if i == 0 else "cell"]) for c in row]
        for i, row in enumerate(rows)
    ]
    table = Table(data, colWidths=[width / n_cols] * n_cols, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7f1")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b0b8c4")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8f9fb")]),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def markdown_to_flowables(md: str, width: float) -> list[Flowable]:
    flow: list[Flowable] = []
    lines = md.splitlines()
    i = 0
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            flow.append(Paragraph(inline(" ".join(paragraph)), STYLES["body"]))
            paragraph.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(ascii_safe(lines[i]))
                i += 1
            flow.append(Preformatted("\n".join(block), STYLES["code"]))
        elif m := re.match(r"^(#{1,3})\s+(.*)", stripped):
            flush_paragraph()
            level = len(m.group(1))
            # keepWithNext does not hold a heading to a list, so also ask for some room below it
            flow.append(CondPageBreak((5 - level) * 1.5 * cm))
            flow.append(Paragraph(inline(m.group(2)), STYLES[f"h{level}"]))
        elif stripped.startswith("|"):
            flush_paragraph()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            flow.append(make_table(rows, width))
            flow.append(Spacer(1, 8))
            continue
        elif re.match(r"^(\s*)([-*]|\d+\.)\s+", line):
            flush_paragraph()
            ordered = bool(re.match(r"^\s*\d+\.", line))
            items: list[str] = []
            while i < len(lines) and (
                re.match(r"^\s*([-*]|\d+\.)\s+", lines[i])
                or (lines[i].startswith("  ") and lines[i].strip() and items)
            ):
                if re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]):
                    items.append(re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i]))
                else:  # continuation line of the previous item
                    items[-1] += " " + lines[i].strip()
                i += 1
            flow.append(
                ListFlowable(
                    [ListItem(Paragraph(inline(t), STYLES["body"]), leftIndent=12) for t in items],
                    bulletType="1" if ordered else "bullet",
                    start="1" if ordered else None,
                    leftIndent=14,
                    bulletFontSize=8 if not ordered else 10,
                )
            )
            continue
        elif not stripped:
            flush_paragraph()
        else:
            paragraph.append(stripped)
        i += 1

    flush_paragraph()
    return flow


def footer(canvas: object, doc: SimpleDocTemplate) -> None:
    canvas.saveState()  # type: ignore[attr-defined]
    canvas.setFont("Helvetica", 8)  # type: ignore[attr-defined]
    canvas.setFillColor(colors.HexColor("#777777"))  # type: ignore[attr-defined]
    canvas.drawString(2 * cm, 1.2 * cm, "Advanced RAG - Implementation Report")  # type: ignore[attr-defined]
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")  # type: ignore[attr-defined]
    canvas.restoreState()  # type: ignore[attr-defined]


def build() -> Path:
    phase_files = sorted(REPORT_DIR.glob("phase-*.md"))
    if not phase_files:
        raise SystemExit(f"No phase-*.md files found in {REPORT_DIR}")

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title="Advanced RAG - Implementation Report",
        author="Advanced RAG project",
    )
    width = A4[0] - 4 * cm

    story: list[Flowable] = [
        Spacer(1, 6 * cm),
        Paragraph("Advanced RAG System", STYLES["title"]),
        Spacer(1, 0.4 * cm),
        Paragraph(
            "Adaptive Retrieval, Self-Correction and Evidence-Backed Answers", STYLES["subtitle"]
        ),
        Spacer(1, 0.3 * cm),
        Paragraph("Implementation Report", STYLES["subtitle"]),
        Spacer(1, 1.5 * cm),
        Paragraph(f"Last updated: {date.today():%d %B %Y}", STYLES["subtitle"]),
        Spacer(1, 2 * cm),
        Paragraph("<b>Contents</b>", STYLES["h3"]),
    ]
    for f in phase_files:
        first_heading = next(
            (ln.lstrip("# ").strip() for ln in f.read_text().splitlines() if ln.startswith("# ")),
            f.stem,
        )
        story.append(Paragraph(inline(first_heading), STYLES["body"]))

    for f in phase_files:
        story.append(PageBreak())
        story.extend(markdown_to_flowables(f.read_text(encoding="utf-8"), width))

    doc.build(story, onFirstPage=lambda c, d: None, onLaterPages=footer)
    return OUTPUT


if __name__ == "__main__":
    print(f"Wrote {build().relative_to(ROOT)}")
