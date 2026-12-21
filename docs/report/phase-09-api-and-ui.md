# Phase 9 - API and User Interface

**Status:** complete | **LLM spend this phase:** $0.00 | **Cumulative spend:** $0.00 of $20.00

Phase 9 was built before Phase 8 because Phase 8, the evaluation with the real model, needs paid API access.

## 1. Goal

Let someone ask a question in a browser and see not only the answer, but also why it should be believed: the quotes behind each claim, the passages they come from, and every step the system took.

```
browser -> Streamlit page (ui/app.py) -> HTTP API (api.py) -> RagPipeline
```

## 2. What was built

| File | Purpose |
|---|---|
| `src/advrag/api.py` | FastAPI service: `/ask`, `/search` and `/health` |
| `src/advrag/llm/factory.py` | Picks the LLM from the config; the Anthropic client goes here |
| `ui/app.py` | Streamlit page |
| `Makefile` | `make api` and `make ui` start the two parts |

## 3. Key design decisions and trade-offs

### 3.1 The page talks to an API, not to the pipeline

Streamlit could import the pipeline directly, with one process fewer to start. The API was kept for two reasons. The embedded vector store allows only one process per folder, so one service should own it along with the models. It also means that a different front end, a script or a test can use the system without knowing how it works inside. The cost is a second terminal window.

The service loads the models and runs one search when it starts, so the first user does not wait for that.

### 3.2 Streamlit, not React

The page is about 120 lines of Python and needs no JavaScript build. React would allow finer control over the layout, but would add a second language and toolchain without showing anything more about retrieval. If a custom front end is needed later, the API stays the same.

### 3.3 Showing the evidence

- **Evidence:** each claim with the verifier's verdict and the exact quotes.
- **Sources:** every passage the model saw, with paper, section and page, and which ones were cited.
- **Steps:** the trace, with the time, search queries and decisions of every step.

A note says when the system had to search again, and what is still missing if the answer is incomplete.

### 3.4 Running without a paid API

`llm.provider` is set to `recorded`, so the example questions get their recorded answers through the full pipeline, with live retrieval. Any other question has no recorded answer. The API then replies with status 503 and a reason, and the page shows the passages found for the question, since search is local and free. It never presents something else as an answer.

### 3.5 Basic protection

- Questions must be 3 to 500 characters long, which also limits what one request can cost.
- When the budget guard refuses a call, the user is told so.
- Paper text and answers are shown literally, so Markdown or links inside a document cannot change the page.
- Both servers listen only on this computer. There is no login or rate limit, so they should not be exposed to the internet as they are.

## 4. Checking it for real

Besides the tests, both servers were started with the real models and index, and the page was used in a Chrome browser:
- The hardest example, which needs two follow-up searches, was answered in 2.3 seconds. This includes no LLM waiting time, because its responses are recorded.
- An out-of-scope question was declined without any search.
- A question with no recorded answer showed the notice and its passages.

## 5. Testing

148 tests in total (11 new), all passing:
- **API:** answer, sources and trace; questions that are too short or too long are rejected; a missing LLM or used-up budget gives a clear 503 while search keeps working.
- **Page:** it runs in Streamlit's test harness against the real API code, with a fake LLM: answered, declined, no LLM, and API not running.
- **LLM factory:** the Anthropic option fails with a clear message until it is connected.

## 6. Interview talking points

- Why the UI is a thin client: one process owns the models and index.
- Making an answer checkable: claim, verdict, quote, page.
- Failing honestly: what the user sees when the LLM is unavailable or the budget is used up.
- Reusing the trace, built for debugging in Phase 0, as a user-facing explanation.
- What would be needed for production: a Qdrant server, authentication, rate limits, several workers.

## 7. Next: Phase 8

The remaining step is the evaluation with the real model: connect the Anthropic client in `llm/factory.py`, replace the recorded responses, and measure answer quality, verifier accuracy, latency and cost.
