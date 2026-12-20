### arxiv/structure (59 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| dense | 0.220 | 0.415 | 0.500 | 0.492 | 0.310 | 0.354 | 8 ms |
| sparse | 0.322 | 0.729 | 0.780 | 0.763 | 0.476 | 0.548 | 1 ms |
| hybrid | 0.271 | 0.576 | 0.686 | 0.678 | 0.399 | 0.468 | 9 ms |
| hybrid + rerank | 0.542 | 0.729 | 0.771 | 0.746 | 0.628 | 0.653 | 958 ms |

### arxiv/fixed (59 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| dense | 0.136 | 0.449 | 0.525 | 0.508 | 0.260 | 0.322 | 8 ms |
| sparse | 0.237 | 0.585 | 0.746 | 0.729 | 0.391 | 0.475 | 1 ms |
| hybrid | 0.203 | 0.517 | 0.636 | 0.627 | 0.336 | 0.407 | 9 ms |
| hybrid + rerank | 0.331 | 0.644 | 0.712 | 0.695 | 0.454 | 0.510 | 1084 ms |

### hotpotqa (200 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| dense | 0.430 | 0.880 | 0.945 | 0.890 | 0.917 | 0.866 | 10 ms |
| sparse | 0.405 | 0.740 | 0.907 | 0.820 | 0.872 | 0.783 | 0 ms |
| hybrid | 0.410 | 0.848 | 0.950 | 0.900 | 0.894 | 0.840 | 11 ms |
| hybrid + rerank | 0.458 | 0.835 | 0.943 | 0.885 | 0.949 | 0.869 | 558 ms |
