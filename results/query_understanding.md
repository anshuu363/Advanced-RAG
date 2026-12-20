### Intent agreement with labelled question types

| Dataset | Agreement |
|---|---|
| arxiv/structure | 64/64 (100%) |
| hotpotqa | 129/200 (64%) |

### arxiv/structure: all (59 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.542 | 0.729 | 0.771 | 0.746 | 0.628 | 0.653 | 753 ms |
| + rewrite/decompose | 0.508 | 0.788 | 0.856 | 0.814 | 0.615 | 0.668 | 1607 ms |
| + HyDE | 0.525 | 0.831 | 0.864 | 0.831 | 0.670 | 0.706 | 1595 ms |
| + both | 0.593 | 0.814 | 0.898 | 0.864 | 0.702 | 0.744 | 2465 ms |

### arxiv/structure: factoid (53 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.585 | 0.792 | 0.830 | 0.830 | 0.658 | 0.699 | 753 ms |
| + rewrite/decompose | 0.566 | 0.849 | 0.906 | 0.906 | 0.659 | 0.718 | 1607 ms |
| + HyDE | 0.566 | 0.887 | 0.906 | 0.906 | 0.687 | 0.741 | 1595 ms |
| + both | 0.660 | 0.868 | 0.943 | 0.943 | 0.749 | 0.796 | 2465 ms |

### arxiv/structure: comparison (4 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.125 | 0.125 | 0.250 | 0.000 | 0.292 | 0.208 | 753 ms |
| + rewrite/decompose | 0.000 | 0.125 | 0.375 | 0.000 | 0.156 | 0.180 | 1607 ms |
| + HyDE | 0.125 | 0.250 | 0.375 | 0.000 | 0.403 | 0.296 | 1595 ms |
| + both | 0.000 | 0.250 | 0.375 | 0.000 | 0.169 | 0.187 | 2465 ms |

### arxiv/structure: multi_hop (2 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.250 | 0.250 | 0.250 | 0.000 | 0.500 | 0.307 | 753 ms |
| + rewrite/decompose | 0.000 | 0.500 | 0.500 | 0.000 | 0.350 | 0.312 | 1607 ms |
| + HyDE | 0.250 | 0.500 | 0.750 | 0.500 | 0.750 | 0.589 | 1595 ms |
| + both | 0.000 | 0.500 | 0.750 | 0.500 | 0.500 | 0.479 | 2465 ms |

### hotpotqa: all (200 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.458 | 0.835 | 0.943 | 0.885 | 0.949 | 0.869 | 476 ms |
| + rewrite/decompose | 0.378 | 0.792 | 0.943 | 0.895 | 0.843 | 0.798 | 1195 ms |
| + HyDE | 0.453 | 0.892 | 0.968 | 0.935 | 0.944 | 0.886 | 901 ms |
| + both | 0.407 | 0.858 | 0.953 | 0.905 | 0.880 | 0.834 | 1618 ms |

### hotpotqa: comparison (34 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.456 | 0.985 | 1.000 | 1.000 | 0.956 | 0.956 | 476 ms |
| + rewrite/decompose | 0.294 | 0.809 | 0.971 | 0.941 | 0.728 | 0.754 | 1195 ms |
| + HyDE | 0.441 | 0.941 | 0.956 | 0.912 | 0.936 | 0.906 | 901 ms |
| + both | 0.368 | 0.868 | 0.956 | 0.912 | 0.831 | 0.822 | 1618 ms |

### hotpotqa: bridge (166 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.458 | 0.804 | 0.931 | 0.861 | 0.947 | 0.851 | 476 ms |
| + rewrite/decompose | 0.395 | 0.789 | 0.937 | 0.886 | 0.866 | 0.807 | 1195 ms |
| + HyDE | 0.455 | 0.883 | 0.970 | 0.940 | 0.946 | 0.882 | 901 ms |
| + both | 0.416 | 0.855 | 0.952 | 0.904 | 0.890 | 0.837 | 1618 ms |
