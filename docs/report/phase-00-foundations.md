# Phase 0 - Foundations

**Status:** complete | **LLM spend this phase:** $0.00 | **Cumulative spend:** $0.00 of $20.00

## 1. Goal

Phase 0 builds the skeleton every later phase plugs into: shared data models, the contracts each component must follow, configuration, tracing, and a hard cost limit on LLM calls. It contains no retrieval or generation logic yet. Its job is to make the later phases easy to build, test and measure.

## 2. What was built

| Module | Purpose |
|---|---|
| `core/models.py` | Domain models: `Document`, `Element`, `Chunk`, `ScoredChunk`, `Query`, `Claim`, `Citation`, `Answer`, plus `SourceSpan` for provenance |
| `core/interfaces.py` | `Protocol` contracts: `DocumentParser`, `Chunker`, `Embedder`, `VectorStore`, `Retriever`, `Reranker`, `LLMClient` |
| `core/registry.py` | Name-to-implementation registries so config chooses each component |
| `core/errors.py` | Exception hierarchy rooted at `AdvRagError` |
| `config.py` | Typed settings: YAML file + environment variable overrides |
| `llm/types.py` | Provider-neutral `LLMRequest`, `LLMResponse`, `TokenUsage` |
| `llm/budgeted.py` | `BudgetedLLM`: wraps any LLM client and enforces the budget on every call |
| `llm/fake.py` | Deterministic fake LLM for tests (no network, no cost) |
| `observability/cost.py` | Price table, persistent cost ledger, `BudgetGuard` |
| `observability/tracing.py` | Nested spans recording timing and decisions per query |
| `observability/logging.py` | Text or JSON logging |
| `scripts/build_report.py` | Builds this PDF from `docs/report/*.md` |
| `.github/workflows/ci.yml` | Lint, type-check and tests on every push |

## 3. Key design decisions and trade-offs

### 3.1 Interfaces as `Protocol`, selected by name from config

Each swappable stage is a `typing.Protocol`. Implementations register under a short name (for example `@CHUNKERS.register("recursive")`), and the config says which one to build.

- **Why:** the evaluation phases compare variants (chunking strategy A vs B, with and without reranking). If each variant is a config value, an ablation is a config change, not a code edit.
- **Protocol vs ABC:** Protocols use structural typing. A class satisfies the contract by having the right methods; it doesn't have to inherit from our base class. Wrappers around third-party libraries and test fakes stay simple, and mypy still checks conformance.
- **Trade-off:** with no shared base class, there's nowhere to put shared behaviour. We use composition (wrappers like `BudgetedLLM`) where needed.

### 3.2 Provenance as first-class fields

Every `Chunk` carries `document_id`, `section_path` (for example `("3 Method", "3.2 Retrieval")`) and a `SourceSpan` (pages and character offsets) from the moment it is created.

- **Why:** a citation is only as precise as the metadata behind it. If page and section information is lost at chunking time, later stages can't recover it.
- **Trade-off:** the models are slightly larger, and parsers must do more work to track positions.

### 3.3 Deterministic content-hash ids

Ids are SHA-256 hashes of content (`stable_id`). Re-ingesting an unchanged file produces the same document and chunk ids.

- **Why:** ingestion becomes idempotent (no duplicates on re-run), and evaluation datasets can refer to "gold" chunk ids across runs.
- **Trade-off:** editing a document changes its ids, so an updated document replaces the old one rather than updating it in place. For this project that is the behaviour we want.

### 3.4 Immutable stored data

`Document`, `Element` and `Chunk` are frozen Pydantic models that reject unknown fields.

- **Why:** they prevent a class of bugs where one stage silently modifies data another stage relies on. Rejecting unknown fields catches typos early.
- **Trade-off:** changing a value means creating a copy (`model_copy`). That cost is negligible here.

### 3.5 Async LLM client, sync CPU work

`LLMClient.complete` is `async`. Parsing, chunking, embedding and reranking are synchronous.

- **Why:** LLM calls are network-bound, and the pipeline will make several in parallel (sub-questions, per-claim checks), so async gives real speed-ups. CPU-bound work gains nothing from async; the orchestrator runs it in a worker thread when needed.
- **Trade-off:** two calling conventions, but the boundary is clear and explained in one place (`core/interfaces.py`).

### 3.6 Configuration precedence: environment > YAML > defaults

Experiment settings live in version-controlled `configs/default.yaml`. Any value can be overridden per machine or per run with `ADVRAG_<SECTION>__<FIELD>`. Unknown keys raise an error.

- **Why:** experiments stay reproducible (the YAML is committed), while quick overrides need no file edits. Strict validation means a misspelled key fails loudly instead of being ignored.
- **Secrets** are never stored in config. The Anthropic SDK reads credentials itself (`ant auth login` or `ANTHROPIC_API_KEY`).

### 3.7 Hard budget enforcement (the $20 limit)

All LLM access goes through `BudgetedLLM`, which works in three steps:

1. **Estimate** an upper bound on the call's cost: input tokens over-estimated as characters / 3 (English averages about 4 characters per token), and output assumed to use the full `max_tokens`.
2. **Reserve** that amount with `BudgetGuard`. The call is refused *before anything is sent* if `spent + outstanding reservations + this reservation` would exceed the total limit ($20), or the optional per-run limit.
3. **Commit** the actual cost from the provider's reported usage to a persistent JSONL ledger, or **release** the reservation if the call failed.

Design points:

- **Why reservations:** a plain "check the total, then call" breaks under concurrency. Ten parallel calls could all pass the check before any of them is recorded. Counting reservations closes that gap; a test fires 10 concurrent calls at a small budget and checks it is never exceeded.
- **Persistent ledger:** the limit applies to *cumulative project spend* across all runs and sessions, not to a single process. The ledger is read incrementally (only bytes added since the last read), so checking it stays cheap, and it is file-locked so parallel processes can't corrupt it.
- **Fail closed:** if the ledger is corrupt, calls are refused rather than allowed with an unknown spend.
- **Accurate pricing:** the price table handles Haiku's long-context tier (prompts over 100K tokens cost more), prompt-cache reads and writes, and the 50% batch discount. A model with no configured price can't be called at all.
- **Limitation:** the actual cost can exceed its reservation only if the provider bills more output tokens than `max_tokens`, which it doesn't. If it ever happens, a warning is logged.

### 3.8 Custom tracing instead of OpenTelemetry

Each query gets a `Tracer`. Pipeline steps open nested spans that record timing, attributes and decisions. LLM spans automatically get model, token and cost attributes. Nesting uses `contextvars`, so it stays correct across parallel `asyncio` tasks, which a test verifies.

- **Why not OpenTelemetry now:** OpenTelemetry needs an exporter and a backend to be useful, while the consumers here are our own UI trace view and evaluation reports.
- **Trade-off:** the span fields deliberately follow OpenTelemetry's model (trace id, span id, parent id, attributes, status), so an exporter can be added later without changing call sites.

## 4. Testing and tooling

- **45 unit tests**, all passing, covering: model validation and JSON round-trips; id determinism; config precedence and strict validation; registry behaviour; price calculation for each tier; ledger persistence, incremental reading and handling of half-written lines; refusing calls when the ledger is corrupt; reservation behaviour under concurrency; per-run vs total limits; and span nesting across async tasks.
- **Tooling:** `uv` for dependency management (with a lockfile, so installs are reproducible); `ruff` for linting and formatting; `mypy --strict` for type checking; `pytest` with `pytest-asyncio`.
- **CI:** GitHub Actions runs lint, type check and tests on every push and pull request.
- **Commands:** `make check` runs all checks; `make report` rebuilds this PDF.

## 5. Interview talking points

- How do you prevent a self-correcting LLM loop from running up costs? Hard budget guard, worst-case reservations, iteration caps (Phase 6), and a persistent ledger that fails closed.
- Why are concurrent budget checks a race condition, and how do reservations fix it?
- Why is citation quality decided at ingestion time? Because provenance is carried as first-class fields from the start.
- Protocol vs ABC, and why registries make ablation studies cheap.
- Why the LLM client is async while embedding and reranking are sync.

## 6. Next: Phase 1

Phase 1 is structure-aware document ingestion. It adds parsers for PDF, DOCX, HTML and Markdown that recover headings, tables and page numbers, and several chunking strategies to compare: fixed-size, recursive, structure-aware, semantic, and parent-child (search small chunks, return the larger section).
