# Phase 5 - Grounded Generation with Citations

**Status:** complete | **LLM spend this phase:** $0.00 | **Cumulative spend:** $0.00 of $20.00

## 1. Goal

Turn retrieved chunks into an answer in which every claim points to a source the reader can check, and decline to answer when the sources don't contain one. This phase also joins the earlier parts into one pipeline:

```
question -> analyze -> out of scope? -> decline
                    -> HyDE -> retrieve top 8 -> generate claims with quotes
                    -> check every quote in code -> cited answer, or decline
```

## 2. What was built

| File | Purpose |
|---|---|
| `generation/generator.py` | Prompt with numbered sources, structured output, citation checks, abstention |
| `pipeline.py` | `RagPipeline.answer(question)`: the full flow, with one trace span per step |
| `evaluation/metrics.py` | `score_answer` (citation recall and precision) and `contains_answer` |
| `scripts/evaluate_generation.py` | Runs the pipeline on 55 questions; writes `results/generation.md` and `results/generation.json` |

## 3. Key design decisions and trade-offs

### 3.1 The model returns claims, not prose

The LLM returns `{"claims": [{"text", "citations": [{"source", "quote"}]}]}`. The answer text, with its `[1]` markers, is assembled in code. The alternative is to let the model write prose with inline markers and parse them out afterwards, which is fragile and leaves unclear which sentence a marker covers. A list of claims is also exactly what Phase 6 needs, since it verifies claims one at a time. The cost is slightly choppier prose.

### 3.2 Every quote is checked in code

Each citation must name a source that was shown and include a quote that appears verbatim in it (ignoring case and spacing) and is at least 3 words long. A claim with no valid citation is dropped. If no claim survives, the system declines to answer.

This catches invented sources and invented quotes for free, with no second model call. **It does not prove that the quote supports the claim.** A real quote can sit next to a wrong statement. That check needs a model and is Phase 6; until then `Claim.verdict` stays empty.

Dropping is strict: a true claim with a slightly misquoted source is lost. The project's aim is that every statement can be traced, so losing a claim is the safer mistake. Dropped claims are logged, so Phase 8 can measure how often the real model misquotes.

### 3.3 Three ways to decline

1. The analyzer marks the question out of scope: no search and no generation call.
2. Retrieval finds nothing: no generation call.
3. The model returns no claims, or none survive the check.

An unusable (non-JSON) response also leads to declining, never to an ungrounded answer.

### 3.4 Eight sources

In Phase 4, recall kept rising between the top 5 and the top 10 results, while more context costs tokens and can distract the model ("Lost in the Middle"). Eight is a compromise, not a tuned value; Phase 8 should test it with the real model. An arXiv answer prompt is about 2,600 tokens (estimated at 4 characters per token), or roughly $0.0004 per answer at the configured Haiku price.

## 4. Results

**Note added in Phase 6.** These numbers were measured with the Phase 4 sub-queries that were later found to leak answers, and with decomposition on. Phase 6 measures the pipeline again without either; use its table for comparisons.

There were no paid calls. Claude Code wrote the 50 answers offline from the exact prompts the pipeline produced. Each recording is keyed by a hash of its full prompt, so if retrieval changes, the run fails instead of scoring an answer against sources it never saw. The five out-of-scope questions need no answer prompt.

| Questions | n | Declined | All evidence retrieved | Citation recall | Citation precision | Contains gold answer |
|---|---|---|---|---|---|---|
| arXiv, answerable | 20 | 0% | 0.65 | 0.78 | 0.73 | - |
| arXiv, factoid | 14 | 0% | 0.93 | 0.93 | 0.80 | - |
| arXiv, comparison | 4 | 0% | 0.00 | 0.38 | 0.50 | - |
| arXiv, multi-hop | 2 | 0% | 0.00 | 0.50 | 0.75 | - |
| arXiv, out of scope | 5 | 100% | - | - | - | - |
| HotpotQA | 30 | 7% | 0.90 | 0.88 | 0.97 | 0.83 |

**Read these as a test of the pipeline, not as a forecast of Haiku's quality:**
- The answers come from a stronger model than Haiku.
- The arXiv gold answers had been visible earlier in the same session, so those answers were not written blind. For HotpotQA, only the first two gold answers had been seen.
- Quotes were checked before being recorded, so the rate of dropped claims was not measured here.
- The arXiv set is not scored for correctness: its gold answers are full sentences, which need an LLM judge (Phase 8).

### 4.1 What the numbers say

1. **Retrieval is the bottleneck for questions spanning two papers.** For all 6 arXiv comparison and multi-hop questions, at least one labelled passage was missing from the 8 sources. Three answers had to say what was missing, for example: "the sources do not state CRAG's own criticism of standard RAG". Phase 6 should turn exactly this signal into another search.
2. **The labels understate quality.** On reading the answers, the other three were complete, because a different passage of the same paper held the same fact. The IRCoT stopping-rule question scores 0 for the same reason. Citation recall and precision are therefore lower bounds.
3. **HotpotQA string matching is also a lower bound.** 25 of 30 answers contain the gold string. Three of the other five name the right answer in different words ("seats 3,677 people" against "3,677 seated").
4. **The two declined HotpotQA questions differ.** In one, the needed page was never retrieved, so declining was right. In the other, the question says "country" where it means "county"; the county's population was in the sources, so declining was a mistake. It was left as recorded, because editing answers after seeing the gold labels would invalidate the measurement.

## 5. Testing

117 tests in total (21 new), all passing:
- **Generator:** numbered markers and provenance; five kinds of bad citation are dropped; four kinds of unusable response lead to declining; no sources means no LLM call.
- **Pipeline:** sub-queries are used only for comparison and multi-hop questions; out-of-scope questions trigger no search; one trace span per step.
- **Metrics and replay:** gold-answer matching, citation scoring, and recordings that match only the identical prompt.

## 6. Interview talking points

- Why the model must return a quote and not only a source number: a quote can be checked in code.
- The difference between "the quote exists" and "the quote supports the claim", and why these are two separate steps.
- Declining as a designed outcome with three triggers, not an error.
- Separating retrieval failures from generation failures by recording whether the evidence was among the sources.
- What recorded answers can and cannot show.

## 7. Next: Phase 6

Phase 6 is adaptive retrieval and self-correction:
- grade whether the retrieved evidence is sufficient, and search again with a new query when it is not;
- check that each quote supports its claim, then revise or drop the claims that fail;
- measure the effect on the six two-paper questions above.
