# Multi-statement slot reservation and runtime router results

Pinned revisions: `retrieval-lab` at `dd57044`, `design-ai-evals-skill` at `51940b2`. Track 1 `structured` rankings matched archived `track1_*.jsonl` traces bit-for-bit on all 62 FinanceBench dev and 768 FinQA queries.

## 1. Multi-statement slot reservation (FinanceBench dev, n=62)

| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| raw BM25 (default) | 41.13% | 40.32% | 0.275 | 0.309 | 0.377 | 1.101 |
| focus BM25 | 66.94% | 59.68% | 0.563 | 0.553 | 0.224 | 0.490 |
| Track 1: structured | 80.11% | 74.19% | 0.623 | 0.647 | 0.364 | 1.026 |
| Slot-reserved (Track 1+) | 86.56% | 83.87% | 0.661 | 0.706 | 0.495 | 1.096 |

Multi-statement slice (`n=11`): `56.06%` → **`92.42%`**. Latency guardrail vs archived `raw` p95: **`1.00×`** (limit ≤ 2.00×, PASS).

| Comparison | Recall change | 95% interval | Better / tied / worse |
|---|---:|---:|---:|
| `slot` vs `structured` | +6.45 pp | +1.82 pp to +13.46 pp | 6 / 56 / 0 |
| `slot` vs `focus` | +19.62 pp | +7.26 pp to +30.16 pp | 18 / 43 / 1 |
| `slot` vs `raw` | +45.43 pp | +26.67 pp to +67.28 pp | 30 / 31 / 1 |

Remaining incomplete after slot reservation (10/62 = 16.13%): financebench_id_00499, financebench_id_01077, financebench_id_00839, financebench_id_01484, financebench_id_00669, financebench_id_01912, financebench_id_00605, financebench_id_02024, financebench_id_00215, financebench_id_00566.

## 2. Post-slot-reserved Gate B router (`evaldesign.hitl.fit`, dev)

Uses runtime signals `judgment` (0.45), `flat_margin` (0.25), and `low_overlap` (0.30) with `capacity=0.60`.

| Max escaped error | Threshold | Escalated | Miss recall | Esc. precision | Escaped error | Sim R@5 (90% T3) | Sim R@5 (oracle) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5.00% | 0.769 | 19/62 (30.65%) | 80.00% | 42.11% | 4.65% | 95.48% | 96.77% |
| 8.00% | 0.772 | 18/62 (29.03%) | 70.00% | 38.89% | 6.82% | 94.03% | 95.16% |
| 10.00% | 0.794 | 17/62 (27.42%) | 60.00% | 35.29% | 8.89% | 93.66% | 94.62% |

## 3. Cross-domain distribution-shift check (Dev Gate A → FinQA)

Fitting `T1_WEIGHTS` (`judgment` + `flat_margin` + `no_stmt`) on FinanceBench dev (threshold `0.623`) and running blind on all 768 FinQA queries escalated only **0.78%** (6/768, miss recall 0.00%, escaped error 33.33%). FinQA rarely uses FinanceBench-style analytical wording (`judgment` almost never fires), proving thresholds must be refit per domain using domain-agnostic signals.

## 4. Blind disjoint-company FinQA validation (44 fit / 44 test companies)

Regression check (`slot` vs `structured`, all 768 FinQA queries): **+0.00 pp** (95% CI +0.00 pp to +0.00 pp, 0 / 768 / 0).

Held-out 44-company test set (`n=361`): Track 1 `structured` = **80.49%**, `bge_dense` = **85.18%**, `hybrid_bge` base incomplete rate = **28.53%**.

### Gate A: Domain-agnostic `Tier 1 → Tier 2 (BGE-small)` (`flat_margin` + `low_top1`)

| Fit cap | Threshold | Blind test esc. | Executed R@5 | vs T1 | p50 ms | p95 ms | Esc. recall | Esc. precision |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20.00% | 0.375 | 21.33% | 81.60% | +1.11 pp | 0.27 | 26.13 | 25.00% | 37.66% |
| 35.00% | 0.301 | 38.23% | 82.06% | +1.57 pp | 0.33 | 31.51 | 37.93% | 31.88% |
| 50.00% | 0.244 | 52.63% | 82.66% | +2.17 pp | 19.32 | 35.17 | 56.03% | 34.21% |

### Gate B: Domain-agnostic `hybrid_bge → Tier 3` (`flat_margin` + `low_overlap`)

| Fit cap | Threshold | Blind test esc. | Esc. recall | Esc. precision | Escaped error (vs base) |
|---:|---:|---:|---:|---:|---:|
| 20.00% | 0.598 | 17.17% | 26.21% | 43.55% | 25.42% (vs 28.53%) |
| 35.00% | 0.520 | 34.07% | 46.60% | 39.02% | 23.11% (vs 28.53%) |
| 50.00% | 0.459 | 43.21% | 52.43% | 34.62% | 23.90% (vs 28.53%) |
