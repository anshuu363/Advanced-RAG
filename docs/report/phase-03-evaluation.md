# Phase 3 - Evaluation Harness

**Status:** complete | **LLM spend this phase:** $0.00 | **Cumulative spend:** $0.00 of $20.00

## 1. Goal

Replace "the results look good" with numbers. Phase 3 builds labelled question sets and retrieval metrics, then measures the Phase 1 and Phase 2 choices: dense vs. sparse vs. hybrid retrieval, with and without reranking, and `fixed` vs. `structure` chunks. Every later phase is judged against this baseline.

## 2. What was built

| File | Purpose |
|---|---|
| `evaluation/datasets.py` | `EvalQuestion` and `Evidence` models, relevance by evidence quote, HotpotQA loader, LLM placeholder |
| `evaluation/metrics.py` | Recall@k, AllFound@k, MRR, nDCG@k, and `evaluate(retriever, questions)` |
| `data/eval/arxiv_questions.jsonl` | 64 hand-written questions on the 27 papers, every evidence quote checked automatically |
| `data/eval/hotpotqa_dev200.jsonl` | 200 HotpotQA questions with their gold paragraphs |
| `scripts/prepare_hotpotqa.py` | Downloads the HotpotQA subset and builds its corpus |
| `scripts/evaluate_retrieval.py` | Runs every set-up on every dataset and writes `results/retrieval.md` |

## 3. Key design decisions and trade-offs

### 3.1 Relevance labels that survive re-chunking

Labelling relevant chunks by id would tie the question set to one chunker: change the chunk size and every label breaks. Instead, each question lists **evidence items**, each a document plus a short verbatim quote (8 to 15 words). A retrieved chunk is relevant if it comes from that document and contains the quote, ignoring case and spacing. The same 64 questions therefore score both chunkers fairly.

A validation function (`unmatched_evidence`) confirms that every quote occurs in both the structure and the fixed chunks. It caught nothing this time, but it would catch a typo, or a quote cut in two by a chunk boundary.

### 3.2 Two question sets that test different things

**arXiv set (64 questions; 59 have evidence).** This is our real corpus: long technical papers, where many chunks share a topic, so the task is finding the *right passage*. It contains:

- 53 single-passage questions, worded as a reader would ask, not copied from the text;
- 4 comparison and 2 multi-hop questions that need evidence from **two papers**;
- 5 out-of-scope questions with no answer in the corpus (e.g. "Who won the 2022 FIFA World Cup?"). Retrieval metrics skip these; they will test whether Phase 6 declines to answer.

**HotpotQA (200 questions).** A standard public multi-hop benchmark. I took the first 200 questions of the dev split (distractor setting) and pooled every question's 10 Wikipedia paragraphs (2 gold, 8 distractors) into one corpus of 1,991 paragraphs. Every question searches the whole pool, and must find *both* gold paragraphs.

### 3.3 Who wrote the questions (and the API placeholder)

To keep API spend at zero for now, the arXiv questions were written in this session, by Claude Code reading sampled passages from every paper, instead of by a paid API call. `generate_questions_with_llm` is a documented placeholder with its prompt already written. Once the Anthropic client is added, it will generate more questions through `BudgetedLLM` and keep only those whose quotes pass validation.

**Known bias:** questions written while looking at a passage tend to reuse its vocabulary. That favours BM25 (the same lexical bias the BEIR paper describes), so the arXiv numbers probably overstate sparse retrieval. HotpotQA, written by crowd workers, acts as the independent check.

### 3.4 Metrics

| Metric | Question it answers |
|---|---|
| Recall@k | What fraction of the needed evidence is in the top k? |
| AllFound@k | Is *all* of it there? Multi-hop answers need every piece. |
| MRR | How high is the first relevant chunk? It matters most when the LLM reads only a few chunks. |
| nDCG@k | Are the relevant chunks near the top? (rank-discounted) |

nDCG gives credit only when a chunk covers evidence not already covered higher up. Otherwise two overlapping fixed-size windows containing the same quote would both count, and the score could exceed 1.

## 4. Results

Full table: `results/retrieval.md`. Top 10 results per question; 30 candidates for fusion and reranking.

**arXiv, structure chunks (59 questions)**

| Set-up | Recall@1 | Recall@5 | AllFound@10 | MRR | nDCG@10 | Latency |
|---|---|---|---|---|---|---|
| Dense | 0.22 | 0.42 | 0.49 | 0.31 | 0.35 | 8 ms |
| Sparse (BM25) | 0.32 | **0.73** | **0.76** | 0.48 | 0.55 | 1 ms |
| Hybrid (RRF) | 0.27 | 0.58 | 0.68 | 0.40 | 0.47 | 9 ms |
| Hybrid + rerank | **0.54** | **0.73** | 0.75 | **0.63** | **0.65** | 960 ms |

**arXiv, fixed chunks (same questions)**

| Set-up | Recall@1 | Recall@5 | AllFound@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| Dense | 0.14 | 0.45 | 0.51 | 0.26 | 0.32 |
| Sparse (BM25) | 0.24 | 0.59 | 0.73 | 0.39 | 0.48 |
| Hybrid (RRF) | 0.20 | 0.52 | 0.63 | 0.34 | 0.41 |
| Hybrid + rerank | 0.33 | 0.64 | 0.70 | 0.45 | 0.51 |

**HotpotQA (200 questions, 1,991 paragraphs)**

| Set-up | Recall@1 | Recall@5 | AllFound@10 | MRR | nDCG@10 | Latency |
|---|---|---|---|---|---|---|
| Dense | 0.43 | **0.88** | 0.89 | 0.92 | 0.87 | 10 ms |
| Sparse (BM25) | 0.41 | 0.74 | 0.82 | 0.87 | 0.78 | under 1 ms |
| Hybrid (RRF) | 0.41 | 0.85 | **0.90** | 0.89 | 0.84 | 11 ms |
| Hybrid + rerank | **0.46** | 0.84 | 0.89 | **0.95** | **0.87** | 560 ms |

(Recall@1 cannot exceed 0.5 on HotpotQA, because every question has two gold paragraphs.)

### 4.1 What the numbers say

1. **Structure-aware chunking wins.** With the full pipeline it lifts MRR from 0.45 to 0.63 and Recall@1 from 0.33 to 0.54 on identical questions. Phase 1's design choice is now measured, not assumed.
2. **Dense retrieval finds the paper but not the passage.** A diagnostic on the 53 single-passage questions: dense search puts the right *paper* in the top 5 for 96% of questions, but the right *passage* for only 45% (BM25: 96% and 79%). One embedding per chunk mostly encodes what the paper is about, so all of a paper's chunks look alike. On HotpotQA, where each paragraph is a different topic, dense search is the best single retriever. Which retriever wins depends on the corpus, which is why hybrid search is the safe default.
3. **Plain RRF can be worse than its best input.** On arXiv, hybrid (0.58 Recall@5) falls between dense (0.42) and sparse (0.73), because RRF trusts both lists equally. On HotpotQA it is close to the best. A weighted RRF is a possible tuning step later.
4. **Reranking fixes the ordering.** The cross-encoder doubles arXiv Recall@1 (0.27 to 0.54) and gives the best MRR on both datasets. It cannot add recall beyond the 30 candidates it is given, and it costs about 0.5 to 1 s per query. That is the trade-off Phase 7 will work on.
5. **Questions spanning two papers fail with a single query.** None of the 6 two-paper questions had all its evidence in the top 10, under any set-up. One query vector or keyword set cannot cover two separate topics. This is the measured reason for Phase 4's query decomposition. The sample is small (6 questions), so treat it as a signal, not a precise number.

**Default kept: hybrid + rerank.** It has the best MRR and Recall@1 on both datasets, and it doesn't depend on which single retriever happens to suit a corpus.

## 5. Testing

86 tests in total (8 new), all passing:
- relevance matching (case and spacing ignored, wrong document rejected, quote-less evidence);
- exact metric values for a perfect ranking, a late hit, no hits, and duplicate evidence that must not push nDCG above 1;
- per-type grouping, with out-of-scope questions skipped;
- quote validation;
- HotpotQA conversion: paragraph pooling, de-duplicated supporting titles.

## 6. Interview talking points

- How do you build a retrieval evaluation set, and keep it valid when chunking changes? (evidence quotes)
- Why did BM25 beat embeddings on research papers? Separate finding the paper from finding the passage.
- Lexical bias in hand-written questions, and why a second independent dataset matters.
- Recall vs. MRR: what each means for what the LLM actually reads.
- Why a bigger chunk-comparison gap shows up in MRR than in Recall@10.
- The two-paper failure as the data-driven motivation for query decomposition.

## 7. Next: Phase 4

Phase 4 is query understanding:
- classify each query's intent (factoid, multi-hop, comparison, out of scope);
- break comparison and multi-hop questions into sub-queries, retrieve for each, and merge the results;
- query rewriting, and HyDE (search with a hypothetical answer passage).

These steps need an LLM. Following your instruction, they will be built against the `LLMClient` interface and tested with the scripted `FakeLLM`; the real Anthropic client is plugged in at the end. Success will be measured on this harness: AllFound@10 on the two-paper questions, and on HotpotQA bridge questions.
