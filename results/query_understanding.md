### Intent agreement with labelled question types

| Dataset | Agreement |
|---|---|
| arxiv/structure | 64/64 (100%) |
| hotpotqa | 129/200 (64%) |

### arxiv/structure: all (59 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.542 | 0.729 | 0.771 | 0.746 | 0.628 | 0.653 | 792 ms |
| + rewrite/decompose | 0.500 | 0.763 | 0.788 | 0.763 | 0.596 | 0.637 | 1619 ms |
| + HyDE | 0.525 | 0.831 | 0.864 | 0.831 | 0.670 | 0.706 | 1623 ms |
| + both | 0.534 | 0.805 | 0.856 | 0.814 | 0.654 | 0.696 | 2510 ms |

### arxiv/structure: factoid (53 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.585 | 0.792 | 0.830 | 0.830 | 0.658 | 0.699 | 792 ms |
| + rewrite/decompose | 0.547 | 0.830 | 0.849 | 0.849 | 0.638 | 0.689 | 1619 ms |
| + HyDE | 0.566 | 0.887 | 0.906 | 0.906 | 0.687 | 0.741 | 1623 ms |
| + both | 0.585 | 0.868 | 0.906 | 0.906 | 0.695 | 0.747 | 2510 ms |

### arxiv/structure: comparison (4 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.125 | 0.125 | 0.250 | 0.000 | 0.292 | 0.208 | 792 ms |
| + rewrite/decompose | 0.000 | 0.125 | 0.250 | 0.000 | 0.087 | 0.110 | 1619 ms |
| + HyDE | 0.125 | 0.250 | 0.375 | 0.000 | 0.403 | 0.296 | 1623 ms |
| + both | 0.000 | 0.250 | 0.375 | 0.000 | 0.144 | 0.174 | 2510 ms |

### arxiv/structure: multi_hop (2 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.250 | 0.250 | 0.250 | 0.000 | 0.500 | 0.307 | 792 ms |
| + rewrite/decompose | 0.250 | 0.250 | 0.250 | 0.000 | 0.500 | 0.307 | 1619 ms |
| + HyDE | 0.250 | 0.500 | 0.750 | 0.500 | 0.750 | 0.589 | 1623 ms |
| + both | 0.250 | 0.250 | 0.500 | 0.000 | 0.583 | 0.416 | 2510 ms |

### hotpotqa: all (200 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.458 | 0.835 | 0.943 | 0.885 | 0.949 | 0.869 | 470 ms |
| + rewrite/decompose | 0.372 | 0.777 | 0.927 | 0.865 | 0.837 | 0.781 | 1219 ms |
| + HyDE | 0.453 | 0.892 | 0.968 | 0.935 | 0.944 | 0.886 | 924 ms |
| + both | 0.403 | 0.835 | 0.948 | 0.895 | 0.876 | 0.823 | 1660 ms |

### hotpotqa: comparison (34 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.456 | 0.985 | 1.000 | 1.000 | 0.956 | 0.956 | 470 ms |
| + rewrite/decompose | 0.279 | 0.794 | 0.971 | 0.941 | 0.713 | 0.741 | 1219 ms |
| + HyDE | 0.441 | 0.941 | 0.956 | 0.912 | 0.936 | 0.906 | 924 ms |
| + both | 0.368 | 0.882 | 0.956 | 0.912 | 0.833 | 0.819 | 1660 ms |

### hotpotqa: bridge (166 questions)

| Set-up | recall@1 | recall@5 | recall@10 | all_found@10 | mrr | ndcg@10 | Median latency |
|---|---|---|---|---|---|---|---|
| question only | 0.458 | 0.804 | 0.931 | 0.861 | 0.947 | 0.851 | 470 ms |
| + rewrite/decompose | 0.392 | 0.774 | 0.919 | 0.849 | 0.862 | 0.789 | 1219 ms |
| + HyDE | 0.455 | 0.883 | 0.970 | 0.940 | 0.946 | 0.882 | 924 ms |
| + both | 0.410 | 0.825 | 0.946 | 0.892 | 0.885 | 0.824 | 1660 ms |
