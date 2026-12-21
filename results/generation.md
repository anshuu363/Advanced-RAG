### arxiv: no retry

| Questions | n | abstained | evidence_retrieved | citation_recall | citation_precision | contains_gold | retries | llm_calls |
|---|---|---|---|---|---|---|---|---|
| all answerable | 20 | 0.00 | 0.65 | 0.75 | 0.71 | - | 0.00 | 4.00 |
| factoid | 14 | 0.00 | 0.93 | 0.93 | 0.80 | - | 0.00 | 4.00 |
| comparison | 4 | 0.00 | 0.00 | 0.25 | 0.38 | - | 0.00 | 4.00 |
| multi_hop | 2 | 0.00 | 0.00 | 0.50 | 0.75 | - | 0.00 | 4.00 |
| out_of_scope | 5 | 1.00 | - | - | - | - | 0.00 | 1.00 |

### arxiv: self-correction

| Questions | n | abstained | evidence_retrieved | citation_recall | citation_precision | contains_gold | retries | llm_calls |
|---|---|---|---|---|---|---|---|---|
| all answerable | 20 | 0.00 | 0.70 | 0.80 | 0.71 | - | 0.25 | 4.50 |
| factoid | 14 | 0.00 | 0.93 | 0.93 | 0.80 | - | 0.00 | 4.00 |
| comparison | 4 | 0.00 | 0.00 | 0.38 | 0.38 | - | 0.75 | 5.50 |
| multi_hop | 2 | 0.00 | 0.50 | 0.75 | 0.75 | - | 1.00 | 6.00 |
| out_of_scope | 5 | 1.00 | - | - | - | - | 0.00 | 1.00 |

### hotpotqa: no retry

| Questions | n | abstained | evidence_retrieved | citation_recall | citation_precision | contains_gold | retries | llm_calls |
|---|---|---|---|---|---|---|---|---|
| all answerable | 30 | 0.03 | 0.97 | 0.88 | 0.98 | 0.80 | 0.00 | 3.97 |
| comparison | 8 | 0.00 | 1.00 | 0.81 | 0.94 | 0.62 | 0.00 | 4.00 |
| bridge | 22 | 0.05 | 0.95 | 0.91 | 1.00 | 0.86 | 0.00 | 3.95 |

### hotpotqa: self-correction

| Questions | n | abstained | evidence_retrieved | citation_recall | citation_precision | contains_gold | retries | llm_calls |
|---|---|---|---|---|---|---|---|---|
| all answerable | 30 | 0.03 | 1.00 | 0.92 | 0.97 | 0.87 | 0.23 | 4.37 |
| comparison | 8 | 0.00 | 1.00 | 0.88 | 0.88 | 0.88 | 0.25 | 4.50 |
| bridge | 22 | 0.05 | 1.00 | 0.93 | 1.00 | 0.86 | 0.23 | 4.32 |
