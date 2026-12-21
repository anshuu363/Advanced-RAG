# Advanced RAG: Adaptive Retrieval with Self-Correction

A retrieval-augmented generation system that goes beyond "embed, search, generate". It:

- parses documents while keeping their structure (sections, tables, pages),
- retrieves with hybrid dense + keyword search, then reranks the results,
- breaks complex questions into smaller ones and routes each query by intent,
- **checks whether the retrieved evidence is enough** and searches again if it isn't,
- **checks each claim in its draft answer** against the evidence, then revises it or declines to answer,
- cites every important statement back to its source document, section and page,
- is evaluated systematically, with an ablation table showing what each component adds.

> Status: **Phase 5 (Grounded generation) complete.** See the roadmap below and
> [`docs/Implementation_Report.pdf`](docs/Implementation_Report.pdf) for detailed notes on each phase.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Foundations: data models, interfaces, config, tracing, cost/budget guard, CI | ✅ |
| 1 | Structure-aware document ingestion and chunking strategies | ✅ |
| 2 | Hybrid retrieval (dense + BM25, RRF fusion, cross-encoder reranking) | ✅ |
| 3 | Evaluation harness (HotpotQA subset + arXiv corpus, retrieval metrics) | ✅ |
| 4 | Query understanding (routing, rewriting, decomposition, HyDE) | ✅ |
| 5 | Grounded generation with citations | ✅ |
| 6 | Adaptive retrieval and self-correction (follow-up searches, claim verification) | ✅ |
| 7 | Efficiency (caching, async, latency/cost tracking) | ✅ |
| 8 | End-to-end evaluation and ablations with the real LLM (last: needs paid API access) | ⏳ |
| 9 | API (FastAPI) and UI (Streamlit) | ✅ |

## Architecture principles

- **Interfaces first.** Every swappable stage (parser, chunker, embedder, retriever, reranker,
  LLM) is a `Protocol` in `advrag.core.interfaces`. Implementations are selected or composed
  from config, so an ablation is a config change.
- **Provenance is first-class.** Chunks carry document id, section path and page/char span from
  the moment they are created, which is what makes citations trustworthy.
- **Deterministic ids.** Content-hash ids make ingestion idempotent and evaluation sets stable.
- **Explicit, traceable control flow.** Every pipeline decision is a traced span.
- **Hard cost limits.** Every LLM call goes through `BudgetedLLM`. It reserves the worst-case
  cost before the call, refuses calls that would exceed the project budget (default **$20**),
  and records the actual cost in a persistent ledger.

## Layout

```
src/advrag/
  config.py               typed settings: YAML + env overrides
  core/models.py          Document, Element, Chunk, Query, Answer, Citation, ...
  core/interfaces.py      Protocols for every pipeline component
  core/registry.py        name -> implementation registries
  ingestion/parsers.py    PDF/DOCX/HTML/Markdown/text -> structured Document
  ingestion/chunkers.py   fixed-size and structure-aware chunking
  ingestion/pipeline.py   parse folders, chunk, save/load JSONL
  retrieval/encoders.py   local ONNX embedder (bge-small) and cross-encoder reranker
  retrieval/vector_store.py  Qdrant dense index (embedded by default, server optional)
  retrieval/retrievers.py dense, BM25, RRF hybrid, reranked retrievers
  retrieval/__init__.py   build_retriever: composes retrievers from config
  evaluation/datasets.py  labelled questions, evidence-quote relevance, HotpotQA loader
  evaluation/metrics.py   retrieval metrics, evaluation loop, citation and answer scoring
  evaluation/search_cache.py  on-disk search cache that makes repeated evaluations fast
  query/analyzer.py       LLM query analysis (intent + rewritten/sub-queries) and HyDE
  generation/generator.py  cited answers; every quote is checked against its source
  generation/verifier.py  drops claims that their cited passages don't support
  pipeline.py             analysis -> retrieval -> cited answer -> verify, retry if incomplete
  api.py                  HTTP API: /ask, /search, /health
  llm/factory.py          picks the LLM from the config (Anthropic client goes here)
  llm/types.py            provider-neutral LLM request/response types
  llm/budgeted.py         budget-enforcing LLM wrapper
  llm/cached.py           disk cache: an identical request is never paid for twice
  llm/fake.py             deterministic LLM for tests; replay() serves recorded responses
  observability/cost.py   pricing, cost ledger, budget guard
  observability/tracing.py  span-based tracing
ui/app.py                 Streamlit page (talks to the API only)
configs/default.yaml      default experiment config
data/eval/                labelled question sets (hand-written arXiv set, HotpotQA subset)
results/                  evaluation outputs (retrieval.md is the comparison table)
docs/report/              per-phase implementation notes (source of the PDF)
```

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create .venv and install all dependency groups
make check              # lint + type-check + tests
make report             # rebuild docs/Implementation_Report.pdf

uv run python scripts/download_arxiv.py          # fetch the 27-paper corpus
uv run python scripts/ingest.py --chunker structure   # parse + chunk + stats
uv run python scripts/build_index.py             # embed chunks into Qdrant (~1.5 min)
uv run python scripts/search.py "What is RRF?" --compare   # dense / sparse / hybrid / +rerank

uv run python scripts/prepare_hotpotqa.py        # HotpotQA subset -> corpus + questions
uv run python scripts/evaluate_retrieval.py      # metrics table -> results/retrieval.md
uv run python scripts/evaluate_query_understanding.py  # -> results/query_understanding.md
uv run python scripts/evaluate_generation.py     # cited answers -> results/generation.md
uv run python scripts/evaluate_efficiency.py     # reranker speed vs quality -> results/efficiency.md
```

### Try it in the browser

After building the index, start the two parts in separate terminals:

```bash
make api                # http://localhost:8000 (interactive docs at /docs)
make ui                 # http://localhost:8501
```

![The page answering a question that needed two follow-up searches](docs/images/ui.png)

The example questions show full answers. Until an LLM is connected, any other question shows the
passages found for it.

No paid LLM calls yet: LLM stages are evaluated with responses recorded offline in
`data/eval/recorded_llm_responses.jsonl`. The Anthropic client is plugged in at the end.

After changing retrieval code, delete `data/processed/searches_*.jsonl` (cached searches).

`evaluate_retrieval.py` expects three Qdrant collections. Build the extra two with
`ADVRAG_RETRIEVAL__CHUNKS_FILE=data/processed/chunks_fixed.jsonl ADVRAG_RETRIEVAL__COLLECTION=chunks_fixed`
and `...chunks_hotpotqa.jsonl ... COLLECTION=hotpotqa` in front of `scripts/build_index.py`.

Qdrant runs embedded (saved under `data/indexes/qdrant`), so nothing else needs to be running.
To use a Qdrant server instead: `docker run -p 6333:6333 qdrant/qdrant` and set
`ADVRAG_RETRIEVAL__QDRANT_URL=http://localhost:6333`.

Configuration lives in `configs/default.yaml`. Override any field with an environment variable
`ADVRAG_<SECTION>__<FIELD>`, e.g. `ADVRAG_BUDGET__TOTAL_LIMIT_USD=5`.
