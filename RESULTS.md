# FinanceBench query policy experiment

## Dev

| Policy | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| raw | 41.13% | 40.32% | 0.275 | 0.309 | 0.366 | 1.125 |
| expand | 58.87% | 51.61% | 0.440 | 0.452 | 0.445 | 1.453 |
| focus | 66.94% | 59.68% | 0.563 | 0.553 | 0.210 | 0.466 |
| strip | 45.97% | 45.16% | 0.292 | 0.334 | 0.351 | 0.762 |

37 filings, 15.78 s parsing, 1.43 s indexing, 6.94 MiB serialized.

| Company | Better | Tied | Worse | Mean change (pp) |
|---|---:|---:|---:|---:|
| 3M | 4 | 3 | 1 | +37.5 |
| Activision Blizzard | 2 | 0 | 0 | +75.0 |
| American Water Works | 2 | 1 | 0 | +50.0 |
| Best Buy | 3 | 5 | 0 | +37.5 |
| Costco | 1 | 0 | 0 | +100.0 |
| Foot Locker | 0 | 2 | 0 | +0.0 |
| General Mills | 4 | 0 | 0 | +75.0 |
| Johnson & Johnson | 1 | 5 | 3 | -27.8 |
| MGM Resorts | 2 | 4 | 1 | +7.1 |
| Netflix | 2 | 0 | 0 | +75.0 |
| Nike | 2 | 2 | 0 | +37.5 |
| Paypal | 1 | 0 | 0 | +100.0 |
| Ulta Beauty | 0 | 6 | 0 | +0.0 |
| Verizon | 1 | 4 | 0 | +20.0 |

## Selection

| Policy | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| raw | 13.71% | 12.90% | 0.112 | 0.118 | 0.601 | 2.092 |
| focus | 45.16% | 37.10% | 0.386 | 0.365 | 0.293 | 1.009 |

34 filings, 24.86 s parsing, 2.39 s indexing, 8.78 MiB serialized.

Focus gained 31.45 percentage points. The paired 95% interval spans 19.33 to 48.11 points across 13 companies.

| Company | Better | Tied | Worse | Mean change (pp) |
|---|---:|---:|---:|---:|
| AES Corporation | 3 | 0 | 0 | +66.7 |
| Adobe | 3 | 2 | 0 | +40.0 |
| Amazon | 3 | 0 | 0 | +83.3 |
| Amcor | 3 | 6 | 0 | +33.3 |
| American Express | 1 | 6 | 0 | +14.3 |
| Boeing | 1 | 7 | 0 | +12.5 |
| CVS Health | 1 | 2 | 1 | -12.5 |
| Corning | 2 | 2 | 0 | +37.5 |
| JPMorgan | 0 | 5 | 0 | +0.0 |
| Lockheed Martin | 3 | 0 | 0 | +83.3 |
| Microsoft | 2 | 0 | 0 | +100.0 |
| Pfizer | 1 | 5 | 0 | +16.7 |
| Walmart | 2 | 1 | 0 | +50.0 |

## Test

| Policy | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| raw | 36.54% | 34.62% | 0.287 | 0.296 | 0.575 | 3.062 |
| focus | 65.38% | 53.85% | 0.613 | 0.577 | 0.312 | 1.399 |

13 filings, 11.49 s parsing, 0.93 s indexing, 3.49 MiB serialized.

Focus gained 28.85 percentage points. The paired 95% interval spans 10.81 to 81.82 points across 5 companies.

| Company | Better | Tied | Worse | Mean change (pp) |
|---|---:|---:|---:|---:|
| AMD | 2 | 6 | 0 | +18.8 |
| Block | 3 | 0 | 0 | +100.0 |
| Coca-Cola | 3 | 0 | 0 | +66.7 |
| Kraft Heinz | 1 | 0 | 0 | +50.0 |
| PepsiCo | 2 | 8 | 1 | +4.5 |

## Verdict

Keep focus for this financial retrieval scenario. It moved the three reviewed
pages from ranks 22, 91 and 68 to 1, 1 and 4 respectively. All five test
companies improved on average, but Block and Coca-Cola contributed five of the
7.5 net recall units. Eleven test questions improved, fourteen tied and one
regressed. Complete evidence rose from 9 to 14 of 26 questions.

The selection loss on CVS dividends illustrates the risk of replacing a question
with generic terms that omit the quarter and share class. The test estimate is
imprecise with only five companies. These results measure annotated pages inside
a known filing. They establish neither answer accuracy nor enterprise routing
quality. Keep the test set closed to further optimization.
