# Phase 1 - Document Ingestion and Chunking

**Status:** complete | **LLM spend this phase:** $0.00 | **Cumulative spend:** $0.00 of $20.00

## 1. Goal

Phase 1 turns raw files into retrievable chunks without losing their structure. Each chunk should know which document, section and page it came from, so later answers can cite their sources precisely.

```
file (PDF / DOCX / HTML / MD / TXT)
  -> parser   -> Document = ordered Elements (title, heading, paragraph, list item, table, code),
                 each with a section path and page number
  -> chunker  -> Chunks (text + document id + section path + page span)
  -> JSONL on disk (indexed in Phase 2)
```

## 2. What was built

| File | Purpose |
|---|---|
| `ingestion/parsers.py` | One parser per format, all producing the same `Document` structure |
| `ingestion/chunkers.py` | Two chunking strategies: `fixed` (baseline) and `structure` (section-aware) |
| `ingestion/pipeline.py` | Parse a file or folder, chunk the documents, save and load JSONL |
| `scripts/download_arxiv.py` | Downloads the corpus: 27 arXiv papers on RAG and retrieval |
| `scripts/ingest.py` | Command-line tool: parse, chunk, save, print statistics |

## 3. Key design decisions and trade-offs

### 3.1 PDFs: a layout model instead of hand-written rules (measured)

PDFs store positioned characters, not structure. I first wrote the usual heuristics: headings are larger or bold-numbered lines, running headers are lines repeated on most pages, tables come from PyMuPDF's table finder. On the real corpus they failed badly:

| | Hand-written rules | PyMuPDF4LLM layout model |
|---|---|---|
| Correct document titles | 1 / 27 (the arXiv ID stamp in the margin is the biggest text on page 1) | 27 / 27 |
| Section headings | Missed in most papers; author names and figure labels taken as headings | Recovered with numbering and levels (1, 1.1, A.2 ...) |
| Word spacing | Broken in some LaTeX PDFs ("Weenhanceauto-regressive...") | Correct |
| Time for 27 papers | 273 s | 109 s |

So PDFs are now converted page by page to Markdown with PyMuPDF4LLM, whose layout model detects headings, tables, reading order and running headers/footers. Our own code then parses that Markdown.

- **Why:** it is better on every measure, and the code is much smaller and easier to explain.
- **Trade-off:** we depend on the library's model. Scanned PDFs (no text layer) are not supported, because OCR is turned off to keep things fast and simple.
- **Licence note:** PyMuPDF is AGPL, which is fine for a personal or portfolio project. A commercial product would need a commercial licence or a different parser.

### 3.2 One Markdown code path for PDF and Markdown files

Because PDFs become Markdown, a single function (`_add_markdown`) builds elements for both. It adds a few cleanup steps:
- strips formatting such as `**bold**`, `<sup>` tags and link URLs,
- drops "picture text": garbled text pulled out of figures (axis labels, diagram boxes),
- rejects false headings: more than 15 words, starting lowercase, or ending in a hyphen (a line cut mid-word).

DOCX (heading styles) and HTML (`h1`-`h6`, `p`, `li`, `table`, `pre`) have their own small parsers, because their structure is explicit and easy to read directly.

### 3.3 Section paths from a heading stack

A shared `_Builder` keeps a stack of open headings. A new heading at level L first closes every open heading at level L or deeper, then opens itself. Every element records the headings it sits under, e.g. `("3 Method", "3.2 Retrieval")`.

A test caught a bug in my first version, which indexed the stack by heading level. That breaks when a document's sections start at `##` (because `#` is the title): "A Appendix" was nested under "1 Method". The pop-then-push version is correct whatever levels a document uses.

### 3.4 Skipping the References section

Reference lists are long, keyword-dense and almost never contain an answer, so they would pollute retrieval. The builder skips everything from a "References" or "Bibliography" heading until the next heading at the same or a higher level, so appendices after the references are kept. This can be switched off per parser.

### 3.5 Two chunking strategies

**Fixed-size (baseline, `fixed`):** a sliding window of 200 words with a 40-word overlap. It ignores structure.

**Structure-aware (`structure`):**

- never crosses a section boundary;
- packs whole paragraphs, list items and tables up to 200 words;
- splits an oversized paragraph at sentence boundaries, and an oversized table by rows, repeating the header row in each piece;
- folds a tiny leftover piece (under 30 words) into the previous chunk;
- starts each chunk with a **context header**: `Document title > Section > Subsection`.

The context header matters because a passage on its own often lacks context. "This method improves recall by 9 points" is much easier to match to a question, and to cite, when it is known to sit under "CRAG > 4.2 Retrieval Evaluator".

**Deliberately left out:**
- *Semantic chunking*, which splits where embedding similarity drops. It needs an embedding pass at ingestion time, and published comparisons show no consistent gain over structure-based splitting.
- *Parent-child chunks* (search small chunks, return the larger section).

Either can be added if the Phase 3 evaluation shows a retrieval gap they would close.

### 3.6 Sizes in words, not tokens

Chunk budgets are counted in words, which avoids pulling in a tokenizer library. English averages about 1.3 tokens per word, so 200 words is roughly 260 tokens: well inside the 512-token limit of typical embedding models, and small enough for precise retrieval.

### 3.7 One bad file doesn't stop the run

`load_documents` records any file that fails to parse in a `{file: error}` map and continues. A corrupt PDF in a folder of hundreds shouldn't abort the whole run.

## 4. Results on the corpus (27 papers)

Parsed elements: 27 titles, 698 headings, 3,100 paragraphs, 279 list items, 217 tables, 93 code blocks.

| | `fixed` (200 words, 40 overlap) | `structure` (200-word budget) |
|---|---|---|
| Chunks | 1,387 | 1,604 |
| Words per chunk (mean / median / p95) | 198 / 200 / 200 | 152 / 162 / 216 |
| **Chunks that mix two or more sections** | **621 (45%)** | **0 (0%)** |
| Chunks with page numbers (for citations) | 100% | 100% |

Structure-aware chunks run somewhat smaller, because a short section yields a short chunk rather than being padded with the next section. They can exceed 200 words because the budget covers the body only: the header and a folded-in leftover piece add a few words. Whether this improves *retrieval* will be measured in Phase 3, not assumed.

**Known limitations:**
- Messy appendix content occasionally confuses the layout model; in the RETRO paper, a line of code was taken for a heading and a figure for a table.
- Equations come out as plain text.
- Scanned PDFs are not supported.

## 5. Testing

67 tests in total (22 new), all passing:
- **Parsers:** structure and section paths for each format; References skipping that resumes at the appendix; false-heading rejection; formatting cleanup; HTML noise removal and nested tags; DOCX styles and tables; PDF headings and page numbers; unsupported or empty files; stable ids.
- **Chunkers:** structure chunks never cross sections; context header and page span; packing to the budget; sentence and table-row splitting; folding tiny leftovers; fixed-window overlap and coverage; and a test showing fixed chunks *do* cross sections.

## 6. Interview talking points

- Why is PDF parsing hard, and what failed with heuristics? Bring the measured comparison in 3.1.
- Why should chunk boundaries follow document structure? 45% of fixed-size chunks mix sections.
- What is a contextual chunk header, and why does it help both retrieval and citation?
- How do you split an oversized table so that each piece still makes sense?
- What did you deliberately not build, and how will you decide whether to add it? Evaluation first.

## 7. Next: Phase 2

Phase 2 is hybrid retrieval:
- dense search with a small local embedding model (`bge-small-en-v1.5`) stored in Qdrant,
- BM25 keyword search,
- Reciprocal Rank Fusion to merge the two result lists,
- cross-encoder reranking of the top candidates.
