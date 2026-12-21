"""The HTTP API and the Streamlit page, without models or a network."""

import json
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from advrag.api import create_app
from advrag.config import load_settings
from advrag.core.errors import BudgetExceededError, ConfigError, NoRecordedResponseError
from advrag.core.models import Chunk, RetrievalSource, ScoredChunk, SourceSpan
from advrag.llm.factory import build_llm
from advrag.llm.fake import FakeLLM
from advrag.llm.types import LLMRequest
from advrag.pipeline import RagPipeline

CHUNK = Chunk(
    id="c1",
    document_id="d1",
    text="RRF sums reciprocal ranks. Costs $5 *each*.",
    chunk_index=0,
    section_path=("2 Method",),
    span=SourceSpan(page_start=3, page_end=3),
    metadata={"title": "Fusion"},
)


class OneChunk:
    def retrieve(self, query: str, k: int, filters: object = None) -> list[ScoredChunk]:
        return [ScoredChunk(chunk=CHUNK, score=1.0, source=RetrievalSource.RERANKED, rank=1)]


def respond(request: LLMRequest) -> str:
    text = request.messages[-1].content
    if "unknown" in text:
        raise NoRecordedResponseError("nothing recorded")
    if "expensive" in text:
        raise BudgetExceededError("limit reached")
    scope = "out_of_scope" if "capital" in text else "factoid"
    claim = {
        "text": "RRF adds reciprocal ranks.",
        "citations": [{"source": 1, "quote": "RRF sums reciprocal ranks"}],
    }
    return {
        "query_analysis": json.dumps({"intent": scope, "queries": []}),
        "hyde": "passage",
        "answer": json.dumps({"claims": [claim], "missing": []}),
        "verify": '{"verdicts": [{"claim": 1, "verdict": "supported"}]}',
    }[request.tag]


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = create_app(lambda: RagPipeline(OneChunk(), FakeLLM(respond, model="recorded")))
    with TestClient(app) as test_client:
        yield test_client


def test_ask_returns_answer_sources_and_trace(client: TestClient) -> None:
    body = client.post("/ask", json={"question": "What is RRF?"}).json()
    assert body["answer"]["text"] == "RRF adds reciprocal ranks. [1]"
    assert body["answer"]["claims"][0]["verdict"] == "supported"
    source = body["sources"][0]
    assert (source["number"], source["title"], source["page"]) == (1, "Fusion", 3)
    assert body["trace"][0]["name"] == "answer_question"


@pytest.mark.parametrize("question", ["", "  a  ", "x" * 501])
def test_bad_questions_are_rejected(client: TestClient, question: str) -> None:
    assert client.post("/ask", json={"question": question}).status_code == 422


@pytest.mark.parametrize(
    ("question", "reason"), [("unknown thing", "No LLM"), ("expensive thing", "budget")]
)
def test_unavailable_llm_is_a_503_and_search_still_works(
    client: TestClient, question: str, reason: str
) -> None:
    response = client.post("/ask", json={"question": question})
    assert response.status_code == 503
    assert reason in response.json()["detail"]
    assert client.post("/search", json={"question": question}).json()[0]["chunk_id"] == "c1"


def test_anthropic_is_still_a_placeholder() -> None:
    settings = load_settings()
    assert build_llm(settings).model == "recorded"
    settings.llm.provider = "anthropic"
    with pytest.raises(ConfigError, match="not connected"):
        build_llm(settings)


# --- Streamlit page -----------------------------------------------------------------------------


@pytest.fixture
def page(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    """The page with its HTTP calls sent to the in-process API."""

    def path(url: str) -> str:
        return httpx.URL(url).path

    monkeypatch.setattr(httpx, "get", lambda url, **_: client.get(path(url)))
    monkeypatch.setattr(httpx, "post", lambda url, json, **_: client.post(path(url), json=json))
    return AppTest.from_file("../../ui/app.py", default_timeout=20).run()


def ask(page: AppTest, question: str) -> AppTest:
    page.text_area[0].set_value(question)
    page.button[0].click().run()
    assert not page.exception
    return page


def test_page_shows_the_answer_with_its_evidence(page: AppTest) -> None:
    ask(page, "What is RRF?")
    shown = " ".join(m.value for m in page.markdown)
    assert r"RRF adds reciprocal ranks\. \[1\]" in shown
    assert "supported by its sources" in shown
    assert "RRF sums reciprocal ranks" in shown


def test_page_falls_back_to_passages_without_an_llm(page: AppTest) -> None:
    ask(page, "unknown thing")
    assert "No LLM is connected" in page.warning[0].value
    assert page.text[0].value == CHUNK.text


def test_page_shows_a_declined_question(page: AppTest) -> None:
    ask(page, "The capital?")
    assert "enough information" in page.warning[0].value


def test_page_explains_when_the_api_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", refuse)
    page = AppTest.from_file("../../ui/app.py", default_timeout=20).run()
    assert "make api" in page.error[0].value
