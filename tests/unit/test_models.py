import pytest
from pydantic import ValidationError

from advrag.core.models import (
    Answer,
    Chunk,
    Citation,
    Claim,
    Document,
    DocumentType,
    Element,
    ElementType,
    SourceSpan,
    stable_id,
)


def test_stable_id_is_deterministic_and_separator_safe() -> None:
    assert stable_id("a", "b") == stable_id("a", "b")
    assert stable_id("ab", "c") != stable_id("a", "bc")
    assert len(stable_id("x")) == 16


def test_document_id_changes_with_content() -> None:
    assert Document.make_id("f.pdf", "v1") != Document.make_id("f.pdf", "v2")


def test_chunk_is_frozen() -> None:
    chunk = Chunk(id="c1", document_id="d1", text="hello", chunk_index=0)
    with pytest.raises(ValidationError):
        chunk.text = "changed"  # type: ignore[misc]


def test_extra_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        Chunk(id="c1", document_id="d1", text="x", chunk_index=0, typo_field=1)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "kwargs",
    [{"page_start": 3, "page_end": 2}, {"char_start": 10, "char_end": 5}, {"page_start": 0}],
)
def test_source_span_rejects_invalid_ranges(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        SourceSpan(**kwargs)


def test_document_round_trips_through_json() -> None:
    doc = Document(
        id="d1",
        source_uri="paper.pdf",
        title="Paper",
        doc_type=DocumentType.PDF,
        elements=(
            Element(
                id="e1",
                type=ElementType.HEADING,
                text="1 Intro",
                section_path=("1 Intro",),
                span=SourceSpan(page_start=1, page_end=1),
            ),
            Element(id="e2", type=ElementType.PARAGRAPH, text="Body.", section_path=("1 Intro",)),
        ),
    )
    restored = Document.model_validate_json(doc.model_dump_json())
    assert restored == doc
    assert restored.text == "1 Intro\n\nBody."


def test_answer_citations_are_deduplicated_in_order() -> None:
    c1 = Citation(chunk_id="c1", document_id="d1")
    c2 = Citation(chunk_id="c2", document_id="d1")
    answer = Answer(
        query_id="q",
        text="...",
        claims=[Claim(text="a", citations=[c1, c2]), Claim(text="b", citations=[c1])],
    )
    assert [c.chunk_id for c in answer.citations] == ["c1", "c2"]
