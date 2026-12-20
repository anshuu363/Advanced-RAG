# Phase 2 - Hybrid Retrieval

**Status:** complete | **LLM spend this phase:** $0.00 | **Cumulative spend:** $0.00 of $20.00

## 1. Goal

Find the chunks most likely to answer a question, using two complementary retrievers and a more accurate second-stage model:

```
query -> dense retriever  (bge-small + Qdrant) -> top 30 --+
      -> sparse retriever (BM25 inverted index) -> top 30 --+
                                                            |
            RRF fusion -> top 30 -> cross-encoder rerank -> top k
```
Each stage is a `Retriever` with the same `retrieve(query, k, filters)` method, so the stages nest: a hybrid retriever wraps two retrievers, and a reranked retriever wraps any retriever. The ablations Phase 3 needs (dense, sparse, hybrid, each with or without reranking) differ only in how the pieces are put together.

## 2. What was built

| File | Purpose |
|---|---|
| `retrieval/encoders.py` | `FastEmbedEmbedder` (bi-encoder) and `CrossEncoderReranker`, both local ONNX models |
| `retrieval/vector_store.py` | `QdrantStore`: dense index with the full chunk stored as each point's payload |
| `retrieval/retrievers.py` | `DenseRetriever`, `BM25Retriever`, `reciprocal_rank_fusion`, `HybridRetriever`, `RerankedRetriever` |
| `retrieval/__init__.py` | `build_retriever(config, chunks)`: combines the pieces according to `retrieval.mode` |
| `scripts/build_index.py` | Embeds every chunk into Qdrant |
| `scripts/search.py` | Command-line search; `--compare` runs all four set-ups side by side |

## 3. Key design decisions and trade-offs

### 3.1 Why two retrievers?

They fail in different ways:
- **Dense** (embeddings) matches meaning: "why do models ignore the middle of the prompt" finds a passage that never uses those words. But it blurs exact tokens: model names, acronyms, numbers.
- **Sparse** (BM25) matches exact terms: "ColBERT", "RRF", "Table 3". But it misses paraphrases.

Running both and merging the results gets most of each one's strengths for little extra cost (both take milliseconds).

### 3.2 Local ONNX models via fastembed, not PyTorch

Both neural models run through fastembed, which executes quantised ONNX models on the CPU.
- **Embedder:** `BAAI/bge-small-en-v1.5`. 384 dimensions, 67 MB, strong on the MTEB retrieval benchmark for its size.
- **Reranker:** `ms-marco-MiniLM-L-6-v2` cross-encoder, about 80 MB.
- **Why:** no PyTorch install (over 1 GB), low memory on an 8 GB laptop (indexing peaked at 460 MB), a light CI, and no API cost.
- **Trade-off:** larger models such as `bge-reranker-base` are somewhat more accurate but several times slower. The model names are config values, so Phase 3 can measure the difference.
- **Detail:** BGE is *asymmetric*. It was trained with the instruction "Represent this sentence for searching relevant passages:" in front of queries only, so the embedder adds it to queries and not to chunks. fastembed does not do this automatically.

### 3.3 Bi-encoder vs. cross-encoder

- A **bi-encoder** embeds the query and each chunk separately. Chunk vectors are computed once at index time, so a search is one query embedding plus a vector lookup: about 8 ms here.
- A **cross-encoder** reads the query and a chunk *together*, so it can judge how they relate (does this passage actually answer this question?). It is more accurate but needs one model call per (query, chunk) pair at query time.
- So the cross-encoder only re-orders the top 30 candidates from the cheap stage. This "retrieve, then rerank" pattern is the standard way to get cross-encoder quality at bi-encoder cost.

### 3.4 Reciprocal Rank Fusion

BM25 scores (around 0 to 25) and cosine similarities (0 to 1) are on unrelated scales, so adding them is meaningless, and normalising them is fragile. RRF uses ranks only:

```
score(chunk) = sum over retrievers of 1 / (60 + rank of chunk in that retriever's list)
```

A chunk ranked 2nd by both retrievers (2/62 = 0.0323) beats one ranked 1st by only one (1/61 = 0.0164). The constant 60 comes from the original RRF paper (Cormack et al., 2009); it stops the very top ranks from dominating. RRF has no parameters to tune and no training data to collect, which is why it is the usual default for hybrid search.

### 3.5 BM25 written from scratch (about 25 lines)

I started with the `rank-bm25` library, and a unit test exposed a problem. Its Okapi IDF, log((N - n + 0.5) / (n + 0.5)), is **zero or negative for any term that appears in half the chunks or more**. Such terms then contribute nothing, and a query made only of them returns no results. I replaced it with a small implementation:
- an inverted index (term to list of (chunk, term frequency)), so a query touches only the chunks that contain its terms;
- Lucene's always-positive IDF, log(1 + (N - n + 0.5) / (n + 0.5));
- standard parameters k1 = 1.5 (how much repeating a term helps) and b = 0.75 (chunk length normalisation);
- tokens are lowercased, stopwords removed and Snowball-stemmed, so "retrieving" matches "retrieval".

It builds in about 0.2 s for 1,604 chunks, so it is rebuilt at start-up instead of saved to disk. One less dependency and one less thing to keep in sync with the vector store.

### 3.6 Qdrant, embedded by default

- **Why Qdrant:** a real vector database, with payload filtering (`{"document_id": ...}`) and the same client API for an embedded store, a local server and the cloud.
- **Embedded mode (the default):** Qdrant runs inside the Python process and saves to `data/indexes/qdrant` (9 MB for this corpus). There is nothing to install or start. Setting `retrieval.qdrant_url` points the same code at a Docker server (`docker run -p 6333:6333 qdrant/qdrant`). That would be needed for several processes, or for millions of vectors, where Qdrant's HNSW index matters.
- **The whole chunk is stored as each point's payload,** so search results come back with their provenance (section path, pages) and need no second lookup.
- **Point ids** are the chunk's content-hash id read as a 64-bit integer, so re-indexing overwrites points instead of duplicating them.
- **Trade-off:** embedded mode allows only one process to open the folder at a time, and it searches by brute force. Both are fine at this scale (about 8 ms per query).

### 3.7 Composition by config, not registries

Phase 0 created name-based registries for every component type. Here, retrieval components are *combined* (dense + sparse + reranker) rather than *chosen* one at a time, so a 20-line `build_retriever` function driven by `retrieval.mode` and `retrieval.reranker_model` is clearer. I removed the four unused retrieval registries; registries remain where one implementation is picked by name (chunkers, LLM clients).

## 4. Results

**Indexing:** 1,604 chunks embedded in 93 s on the M2 CPU (17 chunks/s, peak memory 460 MB). BM25 builds in 0.2 s.

**Query latency** (median over 10 queries, top 5 results, models already loaded):

| Set-up | Median | Max |
|---|---|---|
| Dense | 8 ms | 13 ms |
| Sparse (BM25) | under 1 ms | 1 ms |
| Hybrid (RRF) | 11 ms | 16 ms |
| Hybrid + rerank (30 candidates) | 1,000 ms | 1,180 ms |

The cross-encoder accounts for almost all of the latency. Phase 7 (efficiency) can reduce it, for example with fewer candidates, a smaller model or caching.

**Qualitative check.** On 10 test questions, every set-up ranked a chunk from the right paper first, so paper-level retrieval is easy on this corpus. The differences show up in *which section* comes first:
- *"Why do language models perform worse when the relevant information is in the middle of a long context?"* Dense, sparse and hybrid return the Introduction and Abstract. The reranker brings up section "4 Why Are Language Models Not Robust to Changes in the Position of Relevant Information?", which is the section that actually answers the "why".
- *"ColBERT late interaction"*: only the reranked list includes section "3.3 Late Interaction".
- *"DPR dual encoder in-batch negatives"*: the reranker moved a BEIR chunk above the DPR paper. Reranking is not always better.

These are anecdotes, not measurements. Phase 3 builds a labelled question set and measures Recall@k, MRR and nDCG for each set-up, and only then will we know what reranking is worth for its 1-second cost.

## 5. Testing

78 tests in total (11 new), all passing. The neural models are replaced by small fakes (a hashed bag-of-words embedder and a reverse-order reranker), so the tests run in about 2 s and CI downloads nothing:
- **BM25:** exact-term ranking, no results without shared terms, filters (including nested `metadata.title`), the k limit, empty-corpus error, tokenizer stemming and stopwords.
- **RRF:** the exact fused score, a chunk ranked well by every list beating one ranked first by only one, and fresh ranks.
- **Hybrid and reranked retrievers:** each first-stage retriever is asked for `candidates` results, and the reranker re-orders them.
- **Qdrant (in memory):** full chunk round trip through the payload, idempotent upsert, filtered search, delete by document, mismatched-length error.
- **Config:** `build_retriever` produces the right composition without loading any model.

## 6. Interview talking points

- Dense vs. sparse retrieval: what each misses, with examples from this corpus.
- Why RRF instead of adding scores? Different scales; work through the 2/62 vs. 1/61 example.
- Bi-encoder vs. cross-encoder: the accuracy and cost trade-off, and why rerank only the top 30.
- The BM25 IDF bug found by a unit test, and Lucene's fix.
- Asymmetric embedding models: the BGE query instruction.
- Embedded Qdrant vs. a server, and when HNSW matters.

## 7. Next: Phase 3

Phase 3 is the evaluation harness:
- a labelled question set: a HotpotQA subset (with known supporting passages) plus questions on the arXiv corpus, generated by an LLM and checked by hand;
- retrieval metrics: Recall@k, MRR and nDCG;
- a comparison table: dense, sparse, hybrid and hybrid + rerank, and `fixed` vs. `structure` chunks.

Generating the arXiv questions will be the project's first LLM spend, estimated at well under $1.
