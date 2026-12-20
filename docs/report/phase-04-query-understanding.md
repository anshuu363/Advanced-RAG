# Phase 4 - Query Understanding

**Status:** complete | **LLM spend this phase:** $0.00 | **Cumulative spend:** $0.00 of $20.00

## 1. Goal

Phase 3 showed that one search per question fails when a question needs evidence from two places. Phase 4 adds a step before retrieval that decides what a question needs:

```
question -> query analysis (LLM): intent + search queries
         -> HyDE (LLM, optional): a hypothetical answer passage
         -> run the full retriever once per search query -> fuse with RRF -> top k
```

## 2. What was built

| File | Purpose |
|---|---|
| `query/analyzer.py` | `QueryAnalyzer` (intent + rewritten or decomposed queries, one LLM call) and `HydeGenerator` |
| `retrieval/retrievers.py` | `MultiQueryRetriever`: one search per query, fused with RRF |
| `llm/fake.py` | `replay()`: serves LLM responses recorded ahead of time |
| `data/eval/recorded_llm_responses.jsonl` | 523 recorded responses: an analysis for each of the 264 questions, plus HyDE passages |
| `scripts/evaluate_query_understanding.py` | Compares four query strategies; writes `results/query_understanding.md` |

## 3. Key design decisions and trade-offs

### 3.1 One analysis call, with a safe fallback

A single structured-output call returns `{"intent": ..., "queries": [...]}`:
- a **factoid** gets one rewritten, search-friendly query;
- a **comparison** gets one query per thing being compared;
- a **multi-hop** question gets one query per step;
- **out of scope** gets no queries, so nothing is retrieved and Phase 6 can decline to answer.

Combining intent, rewriting and decomposition in one call costs one LLM round trip instead of three. If the response isn't valid JSON or fails schema validation, the analyzer logs a warning and searches with the original question, so a bad LLM response can reduce quality but never break retrieval. The original question is always searched alongside the generated queries, which guards against a poor rewrite.

### 3.2 HyDE

HyDE (Hypothetical Document Embeddings) asks the LLM to write a short passage that *would* answer the question, then searches with that passage. A passage resembles real passages more than a question does: same vocabulary, same style. It may be factually wrong. It is only a search key and is never shown to the user.

### 3.3 Developing LLM features with no API spend

Following the decision to make no paid API calls for now, every LLM response for the 264 evaluation questions was written in this session by Claude Code, from the question text only (no gold answers or evidence), and saved as `(tag, input) -> output` records. `replay()` turns that file into a `FakeLLM` responder. An unrecorded request raises an error instead of being answered with something made up. The code path is exactly the one the real Anthropic client will use; only the `LLMClient` behind it changes. The script's `--live` flag is the placeholder for that.

**Caveats:**
- These responses come from a stronger model than Haiku, so Phase 8 must re-measure with the real client.
- For the arXiv set, the same session wrote the questions after reading the passages, so its HyDE passages likely echo the true wording. That inflates the HyDE gain on arXiv. HotpotQA has no such leak, because the passages there were never shown.

### 3.4 A measured bug: rerank per sub-query, not once

The first version reranked the fused candidates once, against the original question. Decomposition then changed almost nothing. A trace of the two-paper questions showed why: decomposition *did* lift the evidence in the first stage (for example from rank 9 to rank 2, and from missing to rank 28), but the cross-encoder, scoring every chunk against the full two-part question, pushed down chunks that answer only one part.

The fix was to run the whole pipeline (hybrid search, then reranking) once per search query, and fuse the reranked lists. Recall@10 on arXiv went from no change to +0.13. The trade-off is one reranking pass per query, so latency grows with the number of queries (table below).

## 4. Results

Baseline: hybrid + rerank. All numbers come from `results/query_understanding.md`.

**arXiv, structure chunks (59 questions)**

| Strategy | Recall@1 | Recall@5 | Recall@10 | AllFound@10 | MRR | Latency |
|---|---|---|---|---|---|---|
| Question only | 0.54 | 0.73 | 0.77 | 0.75 | 0.63 | 0.75 s |
| + rewrite/decompose | 0.51 | 0.79 | 0.86 | 0.81 | 0.62 | 1.6 s |
| + HyDE | 0.53 | **0.83** | 0.86 | 0.83 | 0.67 | 1.6 s |
| + both | **0.59** | 0.81 | **0.90** | **0.86** | **0.70** | 2.5 s |

**HotpotQA (200 questions)**

| Strategy | Recall@1 | Recall@5 | Recall@10 | AllFound@10 | MRR | Latency |
|---|---|---|---|---|---|---|
| Question only | **0.46** | 0.84 | 0.94 | 0.89 | **0.95** | 0.48 s |
| + rewrite/decompose | 0.38 | 0.79 | 0.94 | 0.90 | 0.84 | 1.2 s |
| + HyDE | 0.45 | **0.89** | **0.97** | **0.94** | 0.94 | 0.90 s |
| + both | 0.41 | 0.86 | 0.95 | 0.91 | 0.88 | 1.6 s |

**Intent classification** agreed with the labelled type for 64/64 arXiv questions, including all 5 out-of-scope ones. On HotpotQA it agreed for 129/200, mostly because many "bridge" questions are rightly answered with one specific query (e.g. "Ellie Goulding Delirium album writers") and so were classified as factoid.

### 4.1 What the numbers say

1. **HyDE is the most reliable gain.** It improves Recall@5 and AllFound@10 on both datasets (HotpotQA AllFound@10 from 0.89 to 0.94) without hurting MRR. It costs one extra LLM call and one extra search.
2. **Decomposition helps on arXiv but hurts on HotpotQA.** On HotpotQA, MRR drops from 0.95 to 0.84, and comparison questions get worse (AllFound@10 from 1.00 to 0.94). With RRF, every query's list has an equal vote, so two narrow sub-queries can outvote the original question. HotpotQA's distractor paragraphs, chosen to resemble the gold ones, then rise to the top. HotpotQA comparisons were already solved by a single query.
3. **Questions spanning two papers are still hard.** Even with both techniques, AllFound@10 is 0/4 on arXiv comparisons and 1/2 on multi-hop questions (up from 0/2). Some evidence passages never reach any search's top 30. This sample is tiny, so treat it as a signal. Phase 6's adaptive loop (check whether the evidence is sufficient, and search again if not) targets exactly this case.
4. **Cost.** Each extra query adds a reranking pass, so latency roughly doubles to triples (0.5 s to 1.6 s on HotpotQA, 0.75 s to 2.5 s on arXiv). Phase 7 can cut this with fewer rerank candidates, caching, and running the searches in parallel.

**Decision for the pipeline (Phase 5):** always use HyDE; use decomposition only for questions the analyzer labels comparison or multi-hop, and re-measure with the real LLM in Phase 8. A weighted fusion that gives the original question more weight is a candidate fix for point 2, if the data still calls for it.

## 5. Testing

96 tests in total (10 new), all passing:
- **Analyzer:** parsing decompositions; request tag and JSON schema; out-of-scope gives no queries; three kinds of unusable response fall back to the question; an empty query list is filled with the question.
- **HyDE:** passage generation, with the `hyde` tag.
- **Replay:** recorded responses are served, and unrecorded requests are rejected.
- **MultiQueryRetriever:** one search per distinct query, RRF fusion, and the single-query and no-query (out-of-scope) cases.

## 6. Interview talking points

- Query decomposition and HyDE: what each fixes, and when each hurts. The HotpotQA MRR drop is a good discussion point.
- Why the pipeline composes as "rerank each sub-query, then fuse": the trace that found the bug.
- Developing and evaluating LLM components offline with recorded responses, and the bias risks this introduces.
- Equal-weight RRF and sub-queries outvoting the original question; weighted fusion as a fix.
- The latency cost of every extra query, and where to claw it back.

## 7. Next: Phase 5

Phase 5 is grounded generation with citations:
- build the answer prompt from the retrieved chunks, each labelled with its document, section and page;
- require the model to cite a source for each claim, and parse the answer into claims with citations;
- answer "not enough information" when the evidence is missing.

The LLM is again replaced by recorded responses (a placeholder for the Anthropic client), and the citation parsing and grounding checks are tested with `FakeLLM`.
