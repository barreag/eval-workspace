# Track 4 Results: Lazy Docling Packing and PageIndex/GraphRAG Fusion

Measured on FinanceBench `dev` (`n=62`) against frozen baseline `B0` (`PyMuPDF` + `slot`). FinanceBench `selection` and `test` remain strictly sealed.

## 1. All 62 FinanceBench Dev Queries

| Arm | Recall@5 | Complete@5 | MRR@5 | nDCG@5 | Packed Complete | Query p50 / p95 | vs `B0` (95% CI; B/T/W) |
|---|---:|---:|---:|---:|---:|---:|---|
| `B0` (`PyMuPDF` + `slot`) | 86.56% | 52/62 | 0.661 | 0.706 | 52/62 | 0.54 ms / 1.10 ms | baseline |
| `G_note` (`slot` + `Note N` hops) | 88.17% | 53/62 | 0.664 | 0.712 | 53/62 | 1.98 ms / 3.21 ms | +1.61 pp (+0.00 to +5.26 pp; 1/61/0) |
| `G_tree` (`G_note` + PageIndex RRF `0.20`) | 90.59% | 55/62 | 0.573 | 0.647 | 55/62 | 4.10 ms / 10.67 ms | +4.03 pp (-2.50 to +10.87 pp; 4/57/1) |
| `G_hybrid` (`G_tree` + `bge-small` FAISS) | 87.10% | 53/62 | 0.648 | 0.690 | 53/62 | 11.83 s / 15.39 s | +0.54 pp (-2.90 to +4.29 pp; 2/59/1) |

## 2. Baseline Miss Slice (`n=10`)

| Arm | Recall@5 | Complete@5 | Recovered cases |
|---|---:|---:|---|
| `B0` (`PyMuPDF` + `slot`) | 16.67% | 0/10 | none |
| `G_note` (`slot` + `Note N` hops) | 26.67% | 1/10 | `00566` |
| `G_tree` (`G_note` + PageIndex RRF `0.20`) | 51.67% | 4/10 | `01484`, `00605`, `02024`, `00566` |
| `G_hybrid` (`G_tree` + `bge-small` FAISS) | 30.00% | 2/10 | `00499`, `01484` |

## 3. Per-Case Flips Versus `B0`

| Arm | Better | Worse |
|---|---|---|
| `G_note` | `00566` | none |
| `G_tree` | `01484`, `00605`, `02024`, `00566` | `01858` |
| `G_hybrid` | `00499`, `01484` | `01858` |

## 4. Lazy Docling Packing On The Cached Two-Filing Slice

Search page IDs stay frozen. Docling text is overlaid only onto the already-ranked pages of `MGMRESORTS_2022Q4_EARNINGS` and related cached filings (`n=7`).

| Arm | Recall@5 | Packed Complete | Median packed tokens |
|---|---:|---:|---:|
| `B0` PyMuPDF packing | 71.43% | 5/7 | 766 |
| `G_note` PyMuPDF packing | 71.43% | 5/7 | 766 |
| `L_docling_B0` lazy Docling overlay on `B0` pages | 71.43% | 5/7 | 754 |
| `L_docling_G_note` lazy Docling overlay on `G_note` pages | 71.43% | 5/7 | 754 |

## 5. Timed Lazy Docling Subset Parse

Live Docling on `ULTABEAUTY_2023Q4_EARNINGS` ranked pages `[1, 5, 0, 2, 8]` (5 of 9 filing pages) took **257.7 s** (51.55 s/page). Unselected pages unchanged: `True`.

## 6. Verdict

- Keep `G_note` as the financial candidate: Recall@5 88.17% and Complete@5 53/62 versus `B0` 86.56% and 52/62, with no Recall@5 regressions. The paired CI still includes 0, so `selection` stays sealed.
- Keep `G_tree` experimental: Recall@5 90.59%, Complete@5 55/62, MRR 0.573 versus `B0` 0.661; regressions: financebench_id_01858.
- Keep `G_hybrid` experimental: Recall@5 87.10%, Complete@5 53/62; regressions: financebench_id_01858.
- `--arm bm25 --policy raw` remains the general default.
- Lazy Docling is available for packing the already-ranked pages; it does not change search IDs.
- FinanceBench `selection` and `test` stay sealed unless a later selection-split comparison is opened.
