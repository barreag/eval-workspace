# Track 2: Lexical-first contextual BGE-small hybrid

Pinned revisions: `retrieval-lab` at `a1bc1ea`, `design-ai-evals-skill` at `51940b2`. Track 1 `structured` rankings matched archived `track1_*.jsonl` traces bit-for-bit on all 62 dev and 768 FinQA questions.

## FinanceBench development results

62 queries across 14 companies and 37 filings. Lexical-first Stage 2 encoded **692 unique top-15 candidate pages** (1,471 contextual passages, 572.5 s total, 9.23 s/query amortized, 2.15 MiB float32 vectors) vs 14,469 passages / 1499.7 s / 21.20 MiB for full-filing MiniLM.

| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | Pool@10 / @15 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Archived: raw BM25* | *41.13%* | *40.32%* | *0.275* | *0.309* | *—* | *0.38* | *1.10* |
| *Archived: focus BM25* | *66.94%* | *59.68%* | *0.563* | *0.553* | *—* | *0.22* | *0.49* |
| *Archived: Whole-page MiniLM RRF* | *75.00%* | *70.97%* | *0.581* | *0.602* | *—* | *19.36* | *40.34* |
| *Archived: MiniLM passage fusion* | *74.19%* | *69.35%* | *0.556* | *0.583* | *85.48% / —* | *18.51* | *53.29* |
| Track 1: FieldBM25 + Decompose | 80.11% | 74.19% | 0.623 | 0.647 | — / 95.43% | 0.39 | 1.10 |
| Track 1 + archived MiniLM passages (k=12, w=0.35) | 79.57% | 74.19% | 0.651 | 0.664 | 93.82% / — | 13.35 | 30.44 |
| BGE-small contextual top-15 reorder (512 tok) | 65.05% | 62.90% | 0.490 | 0.518 | 92.20% / 95.43% | 26.98 | 47.88 |
| Track 2: Lexical-first + BGE-small (k=12, w=0.45) | 81.18% | 77.42% | 0.676 | 0.683 | 93.01% / 95.43% | 27.69 | 48.67 |

*Note:* `bge_ctx_top15` and `hybrid_bge` latencies above are warm query-time scoring over pre-encoded candidate vectors; cold per-query candidate page encoding averages 9.23 s across dev.

### Paired company-bootstrap comparisons (dev, 10,000 draws, seed 42)

| Comparison | Recall change | 95% interval | Better / tied / worse |
|---|---:|---:|---:|
| `hybrid_minilm` vs `structured` | -0.54 pp | -9.72 pp to +8.70 pp | 4 / 54 / 4 |
| `hybrid_minilm` vs `focus` | +12.63 pp | +0.00 pp to +25.13 pp | 16 / 41 / 5 |
| `hybrid_minilm` vs `rrf` | +4.57 pp | -3.28 pp to +11.72 pp | 10 / 46 / 6 |
| `hybrid_minilm` vs `fusion` | +5.38 pp | -1.37 pp to +12.99 pp | 9 / 48 / 5 |
| `bge_ctx_top15` vs `structured` | -15.05 pp | -29.89 pp to +2.78 pp | 6 / 41 / 15 |
| `bge_ctx_top15` vs `focus` | -1.88 pp | -20.15 pp to +17.13 pp | 16 / 32 / 14 |
| `bge_ctx_top15` vs `rrf` | -9.95 pp | -22.95 pp to +4.11 pp | 8 / 41 / 13 |
| `bge_ctx_top15` vs `fusion` | -9.14 pp | -20.60 pp to +3.53 pp | 9 / 39 / 14 |
| `hybrid_bge` vs `structured` | +1.08 pp | -1.03 pp to +4.31 pp | 2 / 59 / 1 |
| `hybrid_bge` vs `focus` | +14.25 pp | +3.08 pp to +23.38 pp | 15 / 44 / 3 |
| `hybrid_bge` vs `rrf` | +6.18 pp | -3.96 pp to +14.90 pp | 9 / 49 / 4 |
| `hybrid_bge` vs `fusion` | +6.99 pp | -6.25 pp to +21.67 pp | 12 / 43 / 7 |

### Recall@5 by question type (dev)

| Question type | n | structured | hybrid_minilm | bge_ctx_top15 | hybrid_bge |
|---|---:|---:|---:|---:|---:|
| domain-relevant | 19 | 74.56% | 67.54% | 41.23% | 72.81% |
| metrics-generated | 20 | 85.00% | 87.50% | 92.50% | 90.00% |
| novel-generated | 23 | 80.43% | 82.61% | 60.87% | 80.43% |

### Per-company changes (`hybrid_bge` vs `structured`, dev)

| Company | Better | Tied | Worse | Mean change |
|---|---:|---:|---:|---:|
| 3M | 0 | 7 | 1 | -4.17 pp |
| Activision Blizzard | 1 | 1 | 0 | +25.00 pp |
| American Water Works | 0 | 3 | 0 | +0.00 pp |
| Best Buy | 0 | 8 | 0 | +0.00 pp |
| Costco | 0 | 1 | 0 | +0.00 pp |
| Foot Locker | 0 | 2 | 0 | +0.00 pp |
| General Mills | 0 | 4 | 0 | +0.00 pp |
| Johnson & Johnson | 0 | 9 | 0 | +0.00 pp |
| MGM Resorts | 0 | 7 | 0 | +0.00 pp |
| Netflix | 0 | 2 | 0 | +0.00 pp |
| Nike | 1 | 3 | 0 | +12.50 pp |
| Paypal | 0 | 1 | 0 | +0.00 pp |
| Ulta Beauty | 0 | 6 | 0 | +0.00 pp |
| Verizon | 0 | 5 | 0 | +0.00 pp |

Improved vs `structured` (2): financebench_id_07966, financebench_id_04080.

Regressed vs `structured` (1): financebench_id_00499.

## Blind FinQA external transfer

768 queries across 88 companies outside FinanceBench tickers (264 unique pages embedded once, 241.8 s build, 11.81 MiB serialized). Zero parameter tuning after seeing FinQA.

| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| *Archived: raw BM25* | *72.48%* | *58.98%* | *0.635* | *0.612* | *0.30* | *0.63* |
| *Archived: MiniLM dense* | *80.47%* | *67.45%* | *0.744* | *0.715* | *16.81* | *32.04* |
| Track 1: FieldBM25 + Decompose | 79.38% | 66.93% | 0.718 | 0.692 | 0.26 | 0.44 |
| BGE-small dense (512 tok, boilerplate-stripped) | 84.89% | 73.31% | 0.780 | 0.758 | 23.82 | 45.96 |
| Track 2: Lexical-first + BGE-small (k=12, w=0.45) | 83.14% | 71.22% | 0.763 | 0.736 | 24.17 | 46.38 |

### Paired company-bootstrap comparisons (FinQA, 10,000 draws, seed 42)

| Comparison | Recall change | 95% interval | Better / tied / worse |
|---|---:|---:|---:|
| `bge_dense` vs `raw` | +12.41 pp | +9.33 pp to +15.29 pp | 194 / 527 / 47 |
| `bge_dense` vs `structured` | +5.51 pp | +3.15 pp to +8.01 pp | 116 / 600 / 52 |
| `bge_dense` vs `minilm_dense` | +4.42 pp | +2.65 pp to +6.27 pp | 106 / 612 / 50 |
| `hybrid_bge` vs `raw` | +10.67 pp | +8.06 pp to +13.20 pp | 169 / 571 / 28 |
| `hybrid_bge` vs `structured` | +3.76 pp | +2.46 pp to +5.34 pp | 61 / 700 / 7 |
| `hybrid_bge` vs `minilm_dense` | +2.68 pp | +0.52 pp to +4.93 pp | 94 / 613 / 61 |
