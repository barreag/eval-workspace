# BGE and MiniLM reranker comparison

62 FinanceBench development questions across 14 companies. All page labels were scored. Both rerankers used the archived passage-fusion candidates.

| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | Rerank p50 | Rerank p95 |
|---|---:|---:|---:|---:|---:|---:|
| Focused BM25 | 66.94% | 59.68% | 0.563 | 0.553 | — | — |
| Whole-page fusion | 75.00% | 70.97% | 0.581 | 0.602 | — | — |
| Passage fusion | 74.19% | 69.35% | 0.556 | 0.583 | — | — |
| Passage fusion + MiniLM | 62.90% | 58.06% | 0.450 | 0.487 | 917.3 ms | 1167.4 ms |
| Passage fusion + BGE | 62.90% | 61.29% | 0.406 | 0.454 | 5165.6 ms | 7481.3 ms |

| BGE versus | Recall change | Company-bootstrap 95% interval | Better / tied / worse |
|---|---:|---:|---:|
| Passage fusion + MiniLM | +0.00 pp | -7.24 to +8.21 pp | 5 / 51 / 6 |
| Passage fusion | -11.29 pp | -20.55 to -0.78 pp | 5 / 44 / 13 |
| Whole-page fusion | -12.10 pp | -30.28 to +5.56 pp | 8 / 38 / 16 |

Archived passage fusion took 53.3 ms at p95 including retrieval. The reranker timings above cover only the added stage, and were measured in a single same-host replay. MiniLM reproduced all 62 archived top-five lists.

Passage fusion + MiniLM uses 22.7 MiB for model and tokenizer files.

Passage fusion + BGE uses 282.7 MiB for model and tokenizer files.

BGE regressed on these cases versus passage fusion. financebench_id_04672, financebench_id_01865, financebench_id_00807, financebench_id_02987, financebench_id_04103, financebench_id_01484, financebench_id_00956, financebench_id_00711, financebench_id_00382, financebench_id_01912, financebench_id_00603, financebench_id_00605, financebench_id_00216.
