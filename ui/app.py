"""Streamlit front end. It only talks to the HTTP API, so start that first:

make api      # terminal 1
make ui       # terminal 2
"""

from __future__ import annotations

import os
import re
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("ADVRAG_API_URL", "http://localhost:8000")
EXAMPLES = {
    "One fact": "In FLARE, what happens after the model drafts a temporary next sentence?",
    "Two papers, needs follow-up searches": (
        "The original RAG model initializes its retriever from another paper's model. "
        "What negative-sampling trick does that paper's training use?"
    ),
    "Comparison": (
        "How do FLARE and IRCoT differ in what they use as the query for each new retrieval?"
    ),
    "Shared criticism": "What criticism of standard RAG do Self-RAG and CRAG share?",
    "Out of scope": "What is the capital of Australia?",
}
VERDICTS = {
    "supported": ":green[✓ supported by its sources]",
    None: ":orange[not checked]",
}


def escape(text: str) -> str:
    """Show text literally: papers and model output can contain Markdown, LaTeX or links."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|$<>~:])", r"\\\1", text)


def call(path: str, question: str) -> httpx.Response:
    return httpx.post(f"{API_URL}{path}", json={"question": question}, timeout=120)


def show_sources(sources: list[dict[str, Any]], cited: set[str]) -> None:
    for s in sources:
        page = f", p. {s['page']}" if s["page"] else ""
        mark = " (cited)" if s["chunk_id"] in cited else ""
        with st.expander(escape(f"[{s['number']}] {s['title']}{page}") + mark):
            st.caption(escape(s["section"]))
            st.text(s["text"])


def show_answer(result: dict[str, Any]) -> None:
    answer, sources = result["answer"], result["sources"]
    if answer["abstained"]:
        st.warning(answer["text"])
    else:
        st.markdown(escape(answer["text"]))
    if result["retries"]:
        st.info(f"The first answer was incomplete, so it searched again ({result['retries']}x).")
    if answer["missing"]:
        st.caption("Still missing: " + escape("; ".join(answer["missing"])))

    evidence, passages, steps = st.tabs(["Evidence", "Sources", "Steps"])
    numbers = {s["chunk_id"]: s["number"] for s in sources}
    with evidence:
        if not answer["claims"]:
            st.write("No claims were made.")
        for claim in answer["claims"]:
            st.markdown(f"**{escape(claim['text'])}**  \n{VERDICTS[claim['verdict']]}")
            for c in claim["citations"]:
                st.markdown(f"> \\[{numbers[c['chunk_id']]}\\] “{escape(c['quote'])}”")
    with passages:
        if not sources:
            st.write("Nothing was searched.")
        show_sources(sources, {c["chunk_id"] for cl in answer["claims"] for c in cl["citations"]})
    with steps:
        for span in result["trace"]:
            with st.expander(f"{escape(span['name'])} · {span['duration_ms']:.0f} ms"):
                st.json(span["attributes"])


def main() -> None:
    st.set_page_config(page_title="Advanced RAG", page_icon="🔎")
    st.title("Ask 27 papers about RAG")
    try:
        llm = httpx.get(f"{API_URL}/health", timeout=5).json()["llm"]
    except httpx.HTTPError:
        st.error(f"The API is not running at {API_URL}. Start it with `make api`.")
        return
    if llm == "recorded":
        st.caption(
            "No LLM is connected: the examples use recorded answers, and any other question "
            "shows the passages found for it."
        )

    label = st.selectbox("Example", ["Write my own", *EXAMPLES], index=1)
    with st.form("ask"):
        # The key changes with the example, so picking one refills the box.
        question = st.text_area("Question", EXAMPLES.get(label, ""), key=f"q-{label}", height=80)
        submitted = st.form_submit_button("Ask", type="primary")
    if not submitted:
        return
    try:
        with st.spinner("Searching and checking the evidence..."):
            response = call("/ask", question)
            if response.status_code == 422:
                st.error("Please write a question of 3 to 500 characters.")
            elif response.status_code == 503:
                st.warning(response.json()["detail"] + " These are the passages found for it:")
                show_sources(call("/search", question).raise_for_status().json(), set())
            else:
                show_answer(response.raise_for_status().json())
    except httpx.HTTPError as exc:
        st.error(f"The request failed: {exc}")


main()
