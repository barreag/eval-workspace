# Dense retrieval and reciprocal rank fusion

## FinQA evidence units

768 queries from 88 companies.

| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| raw | 72.48% | 58.98% | 0.635 | 0.612 | 0.296 | 0.626 |
| focus | 69.69% | 56.12% | 0.603 | 0.583 | 0.450 | 0.919 |
| dense | 80.47% | 67.45% | 0.744 | 0.715 | 16.811 | 32.035 |
| rrf | 78.05% | 65.62% | 0.705 | 0.678 | 17.540 | 33.084 |

RRF minus focus was +8.36 percentage points (95% company bootstrap interval +5.76 to +10.79).
Fusion helped 135, tied 606 and hurt 27 queries.

- bm took 1.49 seconds to index and used 4.81 MiB serialized.
- dense took 455.26 seconds to index and used 33.99 MiB serialized.

<details><summary>Recall changes by company</summary>

| Company | Better | Tied | Worse | Change (pp) |
|---|---:|---:|---:|---:|
| AAL | 1 | 6 | 0 | +7.14 |
| AAP | 1 | 5 | 0 | +16.67 |
| AAPL | 0 | 11 | 0 | +0.00 |
| ABMD | 6 | 13 | 0 | +23.68 |
| ADI | 0 | 6 | 0 | +0.00 |
| ALLE | 1 | 0 | 0 | +25.00 |
| ALXN | 0 | 2 | 0 | +0.00 |
| AMAT | 0 | 5 | 0 | +0.00 |
| AMT | 1 | 20 | 0 | +4.76 |
| ANSS | 0 | 3 | 0 | +0.00 |
| AON | 7 | 13 | 0 | +30.00 |
| AOS | 1 | 1 | 0 | +25.00 |
| APD | 5 | 16 | 0 | +15.08 |
| APTV | 0 | 3 | 0 | +0.00 |
| BDX | 1 | 4 | 0 | +10.00 |
| BKR | 1 | 3 | 0 | +12.50 |
| BLK | 7 | 18 | 2 | +10.19 |
| BLL | 0 | 12 | 0 | +0.00 |
| C | 3 | 11 | 1 | +6.67 |
| CAG | 2 | 0 | 0 | +100.00 |
| CAT | 1 | 3 | 0 | +12.50 |
| CB | 0 | 7 | 0 | +0.00 |
| CDNS | 5 | 7 | 0 | +33.33 |
| CMCSA | 0 | 3 | 0 | +0.00 |
| CME | 2 | 8 | 0 | +10.00 |
| CNP | 0 | 2 | 0 | +0.00 |
| DISCA | 0 | 4 | 0 | +0.00 |
| DISH | 0 | 3 | 0 | +0.00 |
| DRE | 1 | 9 | 0 | +3.33 |
| DVN | 0 | 4 | 0 | +0.00 |
| ETFC | 0 | 13 | 0 | +0.00 |
| ETR | 20 | 37 | 2 | +14.12 |
| EW | 4 | 6 | 0 | +20.00 |
| FBHS | 1 | 4 | 0 | +10.00 |
| FIS | 0 | 4 | 2 | -16.67 |
| FRT | 1 | 0 | 1 | +12.50 |
| GPN | 5 | 3 | 0 | +21.28 |
| GS | 0 | 16 | 3 | -7.89 |
| HIG | 1 | 4 | 1 | -2.78 |
| HII | 3 | 11 | 0 | +14.29 |
| HOLX | 2 | 12 | 0 | +10.71 |
| HUM | 1 | 3 | 0 | +12.50 |
| HWM | 1 | 2 | 1 | -4.17 |
| ILMN | 2 | 1 | 1 | +25.00 |
| INTC | 0 | 7 | 0 | +0.00 |
| IP | 3 | 22 | 2 | +1.85 |
| IPG | 5 | 14 | 2 | +6.12 |
| JKHY | 0 | 2 | 0 | +0.00 |
| K | 0 | 1 | 1 | -16.67 |
| L | 0 | 4 | 0 | +0.00 |
| LKQ | 0 | 8 | 2 | -10.00 |
| LLY | 0 | 3 | 0 | +0.00 |
| MA | 0 | 2 | 0 | +0.00 |
| MAS | 1 | 7 | 0 | +4.17 |
| MO | 0 | 3 | 1 | -25.00 |
| MRO | 7 | 27 | 1 | +12.86 |
| MS | 2 | 3 | 0 | +20.00 |
| MSI | 1 | 5 | 0 | +8.33 |
| NWS | 0 | 1 | 0 | +0.00 |
| OKE | 0 | 3 | 0 | +0.00 |
| PKG | 1 | 2 | 1 | +0.00 |
| PM | 4 | 22 | 0 | +8.97 |
| PNC | 2 | 25 | 0 | +2.16 |
| PPG | 2 | 6 | 0 | +12.50 |
| RCL | 0 | 2 | 0 | +0.00 |
| RE | 2 | 6 | 0 | +18.75 |
| RSG | 1 | 10 | 0 | +4.55 |
| SLB | 0 | 4 | 0 | +0.00 |
| SNA | 2 | 1 | 0 | +38.89 |
| SNPS | 1 | 3 | 0 | +12.50 |
| SPGI | 1 | 1 | 0 | +25.00 |
| STT | 0 | 7 | 1 | -4.17 |
| STZ | 1 | 3 | 0 | +25.00 |
| SWKS | 0 | 2 | 0 | +0.00 |
| SYY | 0 | 2 | 0 | +0.00 |
| TFX | 0 | 3 | 0 | +0.00 |
| TROW | 0 | 4 | 0 | +0.00 |
| TSCO | 1 | 3 | 0 | +6.25 |
| UA | 1 | 2 | 0 | +16.67 |
| UAA | 2 | 1 | 0 | +33.33 |
| UNP | 6 | 41 | 1 | +6.25 |
| UPS | 0 | 3 | 1 | -12.50 |
| V | 1 | 2 | 0 | +16.67 |
| VLO | 0 | 3 | 0 | +0.00 |
| VNO | 0 | 2 | 0 | +0.00 |
| VRTX | 0 | 3 | 0 | +0.00 |
| VTR | 0 | 4 | 0 | +0.00 |
| ZBH | 1 | 9 | 0 | +5.00 |

</details>

## FinanceBench development pages

62 queries from 14 companies.

| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| raw | 41.13% | 40.32% | 0.275 | 0.309 | 0.750 | 2.117 |
| focus | 66.94% | 59.68% | 0.563 | 0.553 | 0.464 | 1.454 |
| dense | 49.19% | 43.55% | 0.328 | 0.359 | 18.485 | 39.629 |
| rrf | 75.00% | 70.97% | 0.581 | 0.602 | 19.362 | 40.340 |

RRF minus focus was +8.06 percentage points (95% company bootstrap interval -4.76 to +20.00).
Fusion helped 10, tied 49 and hurt 3 queries.


<details><summary>Recall changes by company</summary>

| Company | Better | Tied | Worse | Change (pp) |
|---|---:|---:|---:|---:|
| 3M | 1 | 7 | 0 | +12.50 |
| Activision Blizzard | 1 | 1 | 0 | +25.00 |
| American Water Works | 1 | 2 | 0 | +16.67 |
| Best Buy | 0 | 6 | 2 | -25.00 |
| Costco | 0 | 1 | 0 | +0.00 |
| Foot Locker | 0 | 2 | 0 | +0.00 |
| General Mills | 0 | 4 | 0 | +0.00 |
| Johnson & Johnson | 3 | 6 | 0 | +33.33 |
| MGM Resorts | 2 | 5 | 0 | +21.43 |
| Netflix | 1 | 1 | 0 | +25.00 |
| Nike | 1 | 3 | 0 | +25.00 |
| Paypal | 0 | 1 | 0 | +0.00 |
| Ulta Beauty | 0 | 6 | 0 | +0.00 |
| Verizon | 0 | 4 | 1 | -20.00 |

</details>

