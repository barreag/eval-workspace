# FinanceBench development replay

62 questions, 37 filings, 4,081 pages, 14,469 passages. All questions scored.

| Ranking | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| focus | 66.94% | 59.68% | 0.563 | 0.553 | 0.46 | 1.45 |
| dense | 49.19% | 43.55% | 0.328 | 0.359 | 18.49 | 39.63 |
| passages | 53.23% | 50.00% | 0.371 | 0.406 | 17.92 | 52.29 |
| rrf | 75.00% | 70.97% | 0.581 | 0.602 | 19.36 | 40.34 |
| fusion | 74.19% | 69.35% | 0.556 | 0.583 | 18.51 | 53.29 |
| cross | 62.90% | 58.06% | 0.450 | 0.487 | 995.49 | 1709.59 |

Passage indexing took 1499.7 summed worker-seconds. FAISS indexes occupy 21.20 MiB without text or model weights.

| Change | Recall gain (pp) | 95% interval (pp) | Better / tied / worse |
|---|---:|---:|---:|
| dense to passages | +4.03 | -4.35 to +13.64 | 7 / 50 / 5 |
| rrf to fusion | -0.81 | -12.93 to +8.62 | 5 / 52 / 5 |
| fusion to cross | -11.29 | -18.55 to -3.57 | 5 / 44 / 13 |
| rrf to cross | -12.10 | -29.41 to +3.06 | 8 / 38 / 16 |

The top-ten candidate pool contained 85.48% of the labeled pages on average. A reranker cannot recover evidence outside this pool.

See [protocol and interpretation](CHUNKING.md) for stage definitions and caveats.
