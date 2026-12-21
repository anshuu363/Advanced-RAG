# Phase 7 - Efficiency

**Status:** complete | **LLM spend this phase:** $0.00 | **Cumulative spend:** $0.00 of $20.00

## 1. Goal

Make the system faster and cheaper without making its answers worse. The rule for this phase was to measure first and change only what the measurement points to.

## 2. Where the time goes

Median time per search step on the arXiv corpus (1,604 chunks, MacBook Pro M2):

| Step | Time |
|---|---|
| Query embedding + vector search | 12 ms |
| BM25 | 1 ms |
| Reranking 30 candidates | 803 ms |

About 98% of a search is the cross-encoder, which reads the query together with each of the 30 candidates. Earlier chapters suggested running the searches in parallel; the profile shows why that would not help. Vector search and BM25 are already almost free, and the reranker already uses several CPU cores, so parallel searches would compete for the same cores.

## 3. What was changed

| Change | File | Effect |
|---|---|---|
| int8-quantised reranker | `retrieval/encoders.py` | Search takes about half the time |
| `rerank_depth` setting | `config.py`, `retrieval/retrievers.py` | A knob to trade quality for more speed |
| Query analysis and HyDE run together | `pipeline.py` | One LLM round trip less per question |
| LLM response cache | `llm/cached.py` | A repeated request is instant and free |
| Benchmark | `scripts/evaluate_efficiency.py` | Writes `results/efficiency.md` |

### 3.1 A smaller number format for the same model

The reranker had been running in full precision (32-bit floats), although the code comments said it was quantised. The same model is also published with 8-bit integer weights. It is the same network with rounded weights, so scores shift slightly and the ranking hardly changes.

### 3.2 Batch size and threads: tried and dropped

Sorting chunks by length before batching, which should reduce padding, changed the time by less than 3% (one at a time: 12% faster). Setting 4 threads made no difference and 8 made it slower. None of these was worth extra code.

### 3.3 Two LLM calls at the same time

Query analysis and HyDE both need only the question, so they now run together. An out-of-scope question wastes one HyDE call, about $0.00002, while every other question waits for one round trip less. The saving in seconds is not measured, because no real API has been called yet.

### 3.4 Response cache

`CachedLLM` stores each response on disk under a key made from the model and the entire request, so changing a prompt never returns an old answer. Cut-off or refused responses are not stored. It wraps the budgeted client, so cached answers are never charged. Its main job is to protect the $20 budget in Phase 8: an evaluation that is stopped or repeated pays only for new requests.

Two kinds of caching were left out on purpose:
- **Similar-question caching** can return the answer to a different question, which is wrong for a system built around checked citations.
- **Provider prompt caching** discounts a long prefix shared between requests. Here the fixed instructions are short (under 300 tokens for the analysis call) and the long part, the sources, differs for every question.

## 4. Results

Each question is searched with the question and its HyDE passage, as in the pipeline. Quality uses all questions; latency is the median of 12 questions, one at a time.

**arXiv (59 questions)**

| Reranker | Recall@5 | Recall@10 | AllFound@10 | MRR | Latency |
|---|---|---|---|---|---|
| fp32, top 30 (before) | 0.831 | 0.864 | 0.831 | 0.670 | 1.67 s |
| **int8, top 30 (now)** | 0.831 | 0.856 | 0.814 | 0.676 | **0.87 s** |
| int8, top 20 | 0.831 | 0.839 | 0.797 | 0.656 | 0.62 s |
| int8, top 15 | 0.788 | 0.847 | 0.814 | 0.656 | 0.48 s |
| int8, top 10 | 0.746 | 0.839 | 0.814 | 0.603 | 0.35 s |

**HotpotQA (200 questions)**

| Reranker | Recall@5 | Recall@10 | AllFound@10 | MRR | Latency |
|---|---|---|---|---|---|
| fp32, top 30 (before) | 0.892 | 0.968 | 0.935 | 0.944 | 0.90 s |
| **int8, top 30 (now)** | 0.892 | 0.965 | 0.930 | 0.941 | **0.47 s** |
| int8, top 20 | 0.890 | 0.963 | 0.925 | 0.939 | 0.36 s |
| int8, top 15 | 0.887 | 0.965 | 0.930 | 0.939 | 0.25 s |
| int8, top 10 | 0.892 | 0.960 | 0.920 | 0.939 | 0.24 s |

### 4.1 What the numbers say

1. **int8 is nearly free.** Search is 1.9 times as fast on both datasets, and AllFound@10 drops by one question on each.
2. **Reranking fewer candidates is not free on arXiv.** Going from 30 to 10 lowers Recall@5 from 0.83 to 0.75, because the right passage often sits between rank 10 and 30 before reranking. On HotpotQA it hardly matters. The default stays at 30; `rerank_depth` can be lowered where speed matters more.
3. **The full pipeline scores the same.** On the 55 questions of the Phase 6 evaluation, every score is unchanged for every question.

**Decision:** int8, 30 candidates.

### 4.2 Limits

- Differences of one or two questions are within noise, so the depths of 15 and 20 cannot be ranked reliably against each other.
- The new rankings changed the sources for 32 of the 50 answerable questions, mostly their order. Recorded answers and verdicts were carried over when all their cited passages were still shown. That makes point 3 a check that the needed passages are still retrieved, not that a model would write the same answer.
- The tables in Phases 2 to 4 were measured in full precision. To reproduce them, set `ADVRAG_RETRIEVAL__RERANKER_FILE=onnx/model.onnx`.
- Out-of-scope questions now take two LLM calls, not one.

## 5. Testing

137 tests in total (5 new), all passing:
- **Retrieval:** results below the rerank depth keep their order and correct ranks.
- **Pipeline:** analysis and HyDE really do run at the same time.
- **Response cache:** an identical request is served from disk after a restart; a changed prompt or model misses; a truncated response is not stored.

## 6. Interview talking points

- Profile first: the obvious idea (parallel searches) would have changed 2% of the time.
- Quantisation: what it is, why ranking survives it, and how the claim was tested.
- Recall against latency as a curve, and why the same setting suits one dataset and not the other.
- Which caches are safe (exact match) and which are not (similar question).

## 7. Next: Phase 8

Phase 8 is the end-to-end evaluation with the real model: plug in the Anthropic client behind the budget guard and the response cache, replace the recorded responses, and measure answer quality, verifier accuracy and real cost and latency.
