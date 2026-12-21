# Phase 6 - Adaptive Retrieval and Self-Correction

**Status:** complete | **LLM spend this phase:** $0.00 | **Cumulative spend:** $0.00 of $20.00

## 1. Goal

Phase 5 retrieved once and answered with whatever came back. Phase 6 lets the system notice that an answer is incomplete or unsupported, and act on it:

```
question -> analyze -> HyDE -> retrieve 8 -> draft cited claims -> verify claims
                                   ^                                  |
                                   |     anything missing or rejected?
                                   +--- yes: search for it, add up to 4 sources (max 2 retries)
                                                                      |
                                                          no: final answer, or decline
```

This phase also corrected the Phase 4 measurements (see section 3.5 of that chapter).

## 2. What was built

| File | Purpose |
|---|---|
| `generation/generator.py` | The answer call now also returns `missing`: search queries for what the sources lack |
| `generation/verifier.py` | `ClaimVerifier`: one call per draft, one verdict per claim; drops unsupported claims |
| `pipeline.py` | The retry loop |
| `evaluation/search_cache.py` | Saves search results on disk, so repeated evaluations take seconds |

## 3. Key design decisions and trade-offs

### 3.1 One loop for two problems

Two things can be wrong with a draft: information is missing, or a claim is not supported. Both end up in the same list, `Answer.missing`, and the pipeline has a single rule: while that list is not empty, search for what is in it and write the answer again. An agent framework or a graph of states would do the same with more to explain.

### 3.2 The answer call grades its own evidence

Corrective RAG (CRAG) grades retrieved documents with a separate model before generating. Here the answer call reports what is missing. The model has just read every source and tried to answer, so it can judge what is lacking and it costs no extra call. The trade-off is that a model that wrongly believes its answer is complete stops the loop.

The follow-up queries are written after reading the first results, so they can use facts found there. Decomposition before the search (Phase 4) cannot do that.

### 3.3 Verification is a separate call

Phase 5 checks in code that a quote is real. The verifier checks that the cited passages support the claim: supported, contradicted, or not enough information. It sees only the claims and their cited passages, not the question or the other sources, so it is not tempted to accept a claim because the answer looks right. If its response is unusable, the claims are kept and marked "not checked" (`verdict = None`), because their quotes are still known to be real.

### 3.4 Limits that keep the loop safe

- At most 2 retries, and at most 4 new sources each.
- It stops early when a search returns nothing new.
- New sources are added after the old ones, so existing `[n]` markers stay correct.
- If a retry produces nothing usable, the earlier partial answer is kept.
- Complete answers skip the loop.

## 4. Results

The same 55 questions as Phase 5, with corrected queries and no up-front decomposition. "No retry" drafts and verifies once. The LLM is again replaced by responses written offline by Claude Code.

| Questions | Set-up | All evidence retrieved | Citation recall | Citation precision | Contains gold answer | LLM calls |
|---|---|---|---|---|---|---|
| arXiv, answerable (20) | no retry | 0.65 | 0.75 | 0.71 | - | 4.0 |
| arXiv, answerable (20) | self-correction | **0.70** | **0.80** | 0.71 | - | 4.5 |
| HotpotQA (30) | no retry | 0.97 | 0.88 | **0.98** | 0.80 | 4.0 |
| HotpotQA (30) | self-correction | **1.00** | **0.92** | 0.97 | **0.87** | 4.4 |

Four of 20 arXiv questions and 5 of 30 HotpotQA questions used a retry. All 5 out-of-scope questions were still declined after one call.

### 4.1 What happened in the nine retried questions

1. **Three gained information that the first search had missed.** "Which model initializes RAG's retriever, and what is its negative-sampling trick?" is the clearest case. The first search found DPR's training section but not the link to RAG. The first follow-up failed; the second, which used the name DPR from the sources, found "We use a pre-trained bi-encoder from DPR to initialize our retriever". The other two found IRCoT's query rule and Lee Hazlewood's year of death.
2. **One became complete.** The CRAG half of "What criticism do Self-RAG and CRAG share?" was found, in a different passage from the labelled one.
3. **Three repaired claims the verifier had rejected.** One, on FLARE's trigger, really did need a better source. In the other two, both HotpotQA comparisons, the claim compared two things but cited only one of them. The evidence was already there, so the follow-up search was wasted and only the rewrite helped.
4. **Two searched twice and found nothing.** One asks for the population of a "country" where the question means "county". The other asks for a hedgehog when the source only names the series. Together they cost four extra searches and drafts, for no gain.

### 4.2 How to read these numbers

- **The gold-answer gain on HotpotQA (0.80 to 0.87) is not a net gain over Phase 5.** It comes from the two comparisons whose claims the verifier had dropped; their unverified drafts already contained the gold answer. The real gain is the Hazlewood question, which string matching misses because the gold answer is his full name.
- **The samples are tiny.** On arXiv, the improvement in "all evidence retrieved" is one question.
- **The same model wrote the drafts and the verdicts, and had seen the arXiv gold answers earlier.** So this run shows that the loop works, not how often Haiku notices a gap or a false claim. Phase 8 must measure that, including with deliberately wrong claims.
- **Most drafts were carried over from Phase 5** when the passages they cite were still among the sources. Only the changed ones were written again.
- **Labels understate the gain.** The IRCoT and CRAG facts were found in passages that are not the labelled ones, so their scores did not improve.

### 4.3 Cost

| Questions | No retry | Self-correction |
|---|---|---|
| arXiv | $0.00050 | $0.00065 |
| HotpotQA | $0.00031 | $0.00038 |

Estimated Haiku price per question, at 4 characters per token and without any thinking tokens. A thousand arXiv questions would cost about $0.65, well inside the $20 budget. Retries add 20 to 30% on average, because only questions that need them pay for them.

## 5. Testing

132 tests in total (15 new), all passing:
- **Verifier:** unsupported claims are dropped and become search queries; it sees only cited passages; it declines when every claim fails; unusable verdicts leave claims unchecked.
- **Loop:** complete answers are not retried; missing facts and rejected claims both trigger a search; the retry limit holds; it stops when nothing new is found; a partial answer survives a failed retry.
- **Pipeline and cache:** decomposition runs only when it is switched on and the question needs it; cached searches survive a restart and are not shared between different settings.

## 6. Interview talking points

- How this relates to published methods: CRAG grades documents, Self-RAG trains special tokens, FLARE watches token probabilities. Here one extra output field does the job, with no training.
- Why follow-up queries beat decomposing up front: the second search can use what the first one found (the DPR example).
- "The quote exists" is checked in code and "the quote supports the claim" by a model: the cheap check comes first.
- How the loop is kept from running forever or making an answer worse.
- A verifier has a cost: two of its three rejections were citation gaps, not wrong facts.

## 7. Next: Phase 7

Phase 7 is efficiency: fewer rerank candidates, running searches in parallel, and caching, each measured for its effect on quality and latency.
