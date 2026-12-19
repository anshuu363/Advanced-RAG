import pytest

from advrag.core.models import Document, DocumentType, Element, ElementType, SourceSpan
from advrag.core.registry import CHUNKERS
from advrag.ingestion.chunkers import FixedSizeChunker, StructureChunker


def words(n: int, word: str = "w") -> str:
    return " ".join(f"{word}{i}" for i in range(n))


def make_doc() -> Document:
    def el(i: int, kind: ElementType, text: str, path: tuple[str, ...], page: int) -> Element:
        return Element(
            id=f"e{i}",
            type=kind,
            text=text,
            section_path=path,
            span=SourceSpan(page_start=page, page_end=page),
        )

    intro, method = ("1 Intro",), ("2 Method",)
    return Document(
        id="doc",
        source_uri="paper.pdf",
        title="Paper",
        doc_type=DocumentType.PDF,
        elements=(
            el(0, ElementType.TITLE, "Paper", (), 1),
            el(1, ElementType.HEADING, "1 Intro", intro, 1),
            el(2, ElementType.PARAGRAPH, words(60, "a"), intro, 1),
            el(3, ElementType.PARAGRAPH, words(60, "b"), intro, 2),
            el(4, ElementType.HEADING, "2 Method", method, 2),
            el(5, ElementType.PARAGRAPH, words(50, "c"), method, 3),
        ),
    )


# ---------------------------------------------------------------- structure chunker


def test_structure_chunks_never_cross_sections() -> None:
    chunks = StructureChunker(max_words=200).chunk(make_doc())
    assert [c.section_path for c in chunks] == [("1 Intro",), ("2 Method",)]
    assert all(c.metadata["sections_spanned"] == 1 for c in chunks)


def test_structure_chunk_has_context_header_and_page_span() -> None:
    first = StructureChunker(max_words=200).chunk(make_doc())[0]
    assert first.text.startswith("Paper > 1 Intro\n\n")
    assert "a0" in first.text
    assert "b59" in first.text
    assert (first.span.page_start, first.span.page_end) == (1, 2)  # type: ignore[union-attr]


def test_structure_packs_up_to_budget() -> None:
    chunks = StructureChunker(max_words=100, min_words=10).chunk(make_doc())
    # Intro has two 60-word paragraphs: they don't fit together in 100 words.
    assert [c.section_path for c in chunks] == [("1 Intro",), ("1 Intro",), ("2 Method",)]


def test_oversized_paragraph_is_split_at_sentences() -> None:
    sentence = "This is a sentence with exactly ten words in it."
    doc = make_doc().model_copy(
        update={
            "elements": (
                Element(
                    id="p",
                    type=ElementType.PARAGRAPH,
                    text=" ".join([sentence] * 30),
                    section_path=("S",),
                ),
            )
        }
    )
    chunks = StructureChunker(max_words=100, add_context_header=False).chunk(doc)
    assert len(chunks) == 3
    assert all(c.word_count <= 100 for c in chunks)
    assert all(c.text.endswith("in it.") for c in chunks)  # cut at sentence boundaries


def test_oversized_table_is_split_by_rows_with_header_repeated() -> None:
    rows = "\n".join(f"| r{i} | {words(8)} |" for i in range(40))
    table = f"| name | value |\n| --- | --- |\n{rows}"
    doc = make_doc().model_copy(
        update={
            "elements": (
                Element(id="t", type=ElementType.TABLE, text=table, section_path=("Results",)),
            )
        }
    )
    chunks = StructureChunker(max_words=120, add_context_header=False).chunk(doc)
    assert len(chunks) > 1
    assert all(c.text.startswith("| name | value |\n| --- | --- |") for c in chunks)


def test_tiny_tail_is_merged_into_previous_chunk() -> None:
    doc = make_doc().model_copy(
        update={
            "elements": tuple(
                Element(id=f"p{i}", type=ElementType.PARAGRAPH, text=t, section_path=("S",))
                for i, t in enumerate([words(90), words(5)])
            )
        }
    )
    chunks = StructureChunker(max_words=90, min_words=10, add_context_header=False).chunk(doc)
    assert len(chunks) == 1


def test_without_header_headings_stay_in_text() -> None:
    chunks = StructureChunker(add_context_header=False).chunk(make_doc())
    assert chunks[1].text.startswith("1 Intro")  # chunks[0] is the title on its own


# ---------------------------------------------------------------- fixed-size chunker


def test_fixed_windows_overlap_and_cover_all_words() -> None:
    doc = make_doc()
    chunks = FixedSizeChunker(chunk_words=50, overlap_words=10).chunk(doc)
    assert all(c.word_count <= 50 for c in chunks)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-10:] == second[:10]
    total = sum(len(e.text.split()) for e in doc.elements)
    assert chunks[-1].text.split()[-1] == doc.elements[-1].text.split()[-1]
    assert len(chunks) == 1 + -(-(total - 50) // 40)  # ceil((total - size) / step) + 1


def test_fixed_chunks_can_cross_sections() -> None:
    chunks = FixedSizeChunker(chunk_words=200, overlap_words=0).chunk(make_doc())
    assert chunks[0].metadata["sections_spanned"] > 1  # the weakness structure-aware fixes


def test_invalid_sizes_rejected() -> None:
    with pytest.raises(ValueError, match="overlap_words"):
        FixedSizeChunker(chunk_words=10, overlap_words=10)
    with pytest.raises(ValueError, match="min_words"):
        StructureChunker(max_words=10, min_words=20)


def test_chunk_ids_are_deterministic_and_registered() -> None:
    a = StructureChunker().chunk(make_doc())
    b = CHUNKERS.create("structure").chunk(make_doc())
    assert [c.id for c in a] == [c.id for c in b]
    assert CHUNKERS.names() == ["fixed", "structure"]
