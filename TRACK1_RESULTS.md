# Track 1: Structured lexical ablation and blind FinQA transfer

Pinned revisions: `retrieval-lab` at `8a9bc2d`, `design-ai-evals-skill` at `51940b2`. Both `raw` and `focus` top-5 rankings matched archived traces bit-for-bit on all 62 dev and 768 FinQA questions.

## FinanceBench development ablation

62 queries across 14 companies and 37 filings. Warm latency is the median of 11 trials per query after one warmup.

| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| raw BM25 (default) | 41.13% | 40.32% | 0.275 | 0.309 | 0.377 | 1.101 |
| focus BM25 (prior best lexical) | 66.94% | 59.68% | 0.563 | 0.553 | 0.224 | 0.490 |
| Exp 1: Dual-lexical BM25 (k=12, w=0.4) | 70.97% | 62.90% | 0.509 | 0.535 | 0.348 | 0.903 |
| Exp 2: Decomposed BM25 (k=12, w=0.45) | 73.66% | 67.74% | 0.545 | 0.562 | 0.457 | 1.539 |
| Exp 3: FieldBM25 + Decompose (k=12, w=0.45) | 80.11% | 74.19% | 0.623 | 0.647 | 0.339 | 0.960 |
| *Archived ref: Whole-page RRF (MiniLM)* | *75.00%* | *70.97%* | *0.581* | *0.602* | *19.36* | *40.34* |
| *Archived ref: Passage fusion (MiniLM)* | *74.19%* | *69.35%* | *0.556* | *0.583* | *18.51* | *53.29* |

Guardrail check (dev): `structured` p95 / `raw` p95 = **0.87×** (limit ≤ 2.00×, PASS). Complete@5: 74.19% vs 59.68% (`focus`) and 40.32% (`raw`).

### Paired company-bootstrap comparisons (dev, 10,000 draws, seed 42)

| Comparison | Recall change | 95% interval | Better / tied / worse |
|---|---:|---:|---:|
| `dual` vs `focus` | +4.03 pp | -2.94 pp to +11.03 pp | 6 / 53 / 3 |
| `decompose` vs `focus` | +6.72 pp | -2.38 pp to +14.22 pp | 10 / 46 / 6 |
| `structured` vs `focus` | +13.17 pp | +1.02 pp to +22.81 pp | 13 / 46 / 3 |
| `dual` vs `raw` | +29.84 pp | +16.94 pp to +46.74 pp | 26 / 33 / 3 |
| `decompose` vs `raw` | +32.53 pp | +18.47 pp to +47.58 pp | 24 / 37 / 1 |
| `structured` vs `raw` | +38.98 pp | +20.43 pp to +59.93 pp | 28 / 33 / 1 |

### Recall@5 by question type (dev)

| Question type | n | raw | focus | dual | decompose | structured |
|---|---:|---:|---:|---:|---:|---:|
| domain-relevant | 19 | 39.47% | 60.53% | 55.26% | 69.30% | 74.56% |
| metrics-generated | 20 | 5.00% | 80.00% | 80.00% | 70.00% | 85.00% |
| novel-generated | 23 | 73.91% | 60.87% | 76.09% | 80.43% | 80.43% |

### Per-company changes (`structured` vs `focus`, dev)

| Company | Better | Tied | Worse | Mean change |
|---|---:|---:|---:|---:|
| 3M | 3 | 5 | 0 | +33.33 pp |
| Activision Blizzard | 0 | 1 | 1 | -50.00 pp |
| American Water Works | 1 | 2 | 0 | +16.67 pp |
| Best Buy | 0 | 8 | 0 | +0.00 pp |
| Costco | 0 | 1 | 0 | +0.00 pp |
| Foot Locker | 0 | 2 | 0 | +0.00 pp |
| General Mills | 1 | 3 | 0 | +12.50 pp |
| Johnson & Johnson | 3 | 5 | 1 | +27.78 pp |
| MGM Resorts | 2 | 5 | 0 | +28.57 pp |
| Netflix | 1 | 1 | 0 | +25.00 pp |
| Nike | 1 | 3 | 0 | +25.00 pp |
| Paypal | 0 | 1 | 0 | +0.00 pp |
| Ulta Beauty | 0 | 5 | 1 | -16.67 pp |
| Verizon | 1 | 4 | 0 | +10.00 pp |

Improved vs `focus` (13): financebench_id_00499, financebench_id_01226, financebench_id_01858, financebench_id_00070, financebench_id_10136, financebench_id_01488, financebench_id_01490, financebench_id_01491, financebench_id_01911, financebench_id_01254, financebench_id_04458, financebench_id_04302, financebench_id_02024.

Regressed vs `focus` (3): financebench_id_02987, financebench_id_00711, financebench_id_00605.

### Index build time and serialized size (dev)

- `BM25`: 1.76 s total across 37 filings, 6.94 MiB serialized (`pickle` protocol 5).
- `FieldBM25`: 9.14 s total across 37 filings, 31.73 MiB serialized (`pickle` protocol 5).

## Blind FinQA external transfer

768 queries across 88 companies outside FinanceBench tickers. Parameters were frozen prior to running FinQA. Warm latency is the median of 3 trials per query.

| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| raw BM25 (default) | 72.48% | 58.98% | 0.635 | 0.612 | 0.057 | 0.094 |
| focus BM25 (prior best lexical) | 69.69% | 56.12% | 0.603 | 0.583 | 0.097 | 0.154 |
| Exp 1: Dual-lexical BM25 (k=12, w=0.4) | 80.18% | 68.23% | 0.711 | 0.692 | 0.101 | 0.178 |
| Exp 2: Decomposed BM25 (k=12, w=0.45) | 80.05% | 67.84% | 0.709 | 0.689 | 0.113 | 0.202 |
| Exp 3: FieldBM25 + Decompose (k=12, w=0.45) | 79.38% | 66.93% | 0.718 | 0.692 | 0.109 | 0.200 |

### Paired company-bootstrap comparisons (FinQA, 10,000 draws, seed 42)

| Comparison | Recall change | 95% interval | Better / tied / worse |
|---|---:|---:|---:|
| `dual` vs `raw` | +7.70 pp | +4.97 pp to +10.37 pp | 137 / 594 / 37 |
| `decompose` vs `raw` | +7.57 pp | +5.27 pp to +9.82 pp | 131 / 601 / 36 |
| `structured` vs `raw` | +6.90 pp | +4.17 pp to +9.48 pp | 131 / 593 / 44 |
| `dual` vs `focus` | +10.49 pp | +7.81 pp to +13.15 pp | 151 / 596 / 21 |
| `decompose` vs `focus` | +10.36 pp | +7.93 pp to +12.91 pp | 148 / 596 / 24 |
| `structured` vs `focus` | +9.69 pp | +7.06 pp to +12.24 pp | 146 / 592 / 30 |

FinQA index builds (768 repeated per-question units): `BM25` 0.55 s / 4.81 MiB, `FieldBM25` 3.61 s / 12.89 MiB.
