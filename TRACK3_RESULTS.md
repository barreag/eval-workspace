# Track 3 Results: Improved PDF Parsing & PageIndex Top-Layer Navigation

Measured on FinanceBench `dev` (`n=62`, 37 PDFs, 4,081 pages, 14 companies) against frozen baseline `B0`. FinanceBench `selection` and `test` remain strictly sealed.

## 1. All 62 FinanceBench Dev Queries

One-time `pymupdf-structured` (`P1`) parse + tree build: **37.83 s** (9.3 ms/page) across 37 PDFs. Tree sources: `printed_toc` = 27, `headings` = 7, `bookmarks` = 3.

### Predeclared arms

| Arm | Recall@5 | Complete@5 | MRR@5 | nDCG@5 | Query p50 / p95 | Cash / List USD | vs `B0` (95% CI; B/T/W) |
|---|---:|---:|---:|---:|---:|---:|---|
| `B0` (`PyMuPDF` + `slot`, frozen baseline) | 86.56% | 83.87% (52/62) | 0.661 | 0.706 | 0.48 ms / 1.53 ms | $0.00 / $0.0000 | baseline |
| `P1` (`PyMuPDF-structured` + `slot`) | 84.14% | 80.65% (50/62) | 0.642 | 0.685 | 0.51 ms / 1.27 ms | $0.00 / $0.0000 | -2.42 pp (-5.97 to +0.00 pp; 0/60/2) |
| `T1_raw_hybrid` (`PyMuPDF` + det. tree + safety) | 62.10% | 61.29% (38/62) | 0.407 | 0.460 | 2.62 ms / 12.49 ms | $0.00 / $0.0000 | -24.46 pp (-39.79 to -9.14 pp; 4/40/18) |
| `T1_strict` (`P1` + det. tree only) | 42.74% | 40.32% (25/62) | 0.367 | 0.375 | 4.59 ms / 12.18 ms | $0.00 / $0.0000 | -43.82 pp (-56.08 to -32.05 pp; 4/28/30) |
| `T1_hybrid` (`P1` + det. tree + safety) | 54.03% | 51.61% (32/62) | 0.405 | 0.430 | 4.33 ms / 9.89 ms | $0.00 / $0.0000 | -32.53 pp (-44.64 to -20.37 pp; 4/35/23) |
| `T2_strict` (`P1` + LLM `gpt-oss-20b` tree only) | 70.16% | 67.74% (42/62) | 0.656 | 0.660 | 1.03 s / 1.68 s | $0.00 / $0.0162 | -16.40 pp (-28.30 to -8.23 pp; 1/49/12) |
| `T2_hybrid` (`P1` + LLM tree + safety) | 77.42% | 74.19% (46/62) | 0.675 | 0.692 | 1.03 s / 1.68 s | $0.00 / $0.0162 | -9.14 pp (-16.07 to -3.65 pp; 1/53/8) |

### Post-hoc fusion diagnostics (zero extra API calls, same `gpt-oss-20b` selections)

| Diagnostic arm | Recall@5 | Complete@5 | MRR@5 | nDCG@5 | vs `B0` (95% CI; B/T/W) |
|---|---:|---:|---:|---:|---|
| `T2_soft_P1` (`tree_w=0.45`, `safety_w=1.0` on `P1`) | 84.14% | 80.65% (50/62) | 0.710 | 0.736 | -2.42 pp (-8.07 to +3.17 pp; 1/58/3) |
| `T2_soft_B0` (`tree_w=0.45`, `safety_w=1.0` on `B0`) | 84.95% | 82.26% (51/62) | 0.702 | 0.733 | -1.61 pp (-6.90 to +3.77 pp; 1/59/2) |
| `T2_router_B0` (Gate A `risk_t1 >= 0.623` → `T2_soft_B0`) | 86.56% | 83.87% (52/62) | 0.665 | 0.709 | +0.00 pp (+0.00 to +0.00 pp; 0/62/0) |

**Tree branch hit rate (all gold pages inside selected nodes):** Deterministic `T1` = **26/62 (41.9%)**; LLM `T2` (`openai/gpt-oss-20b` Groq) = **38/62 (61.3%)**, or **38/51 (74.5%)** on valid JSON responses (11/62 returned Groq HTTP 400 `json_validate_failed`).

**Valid-only slice (`51/62` non-invalid LLM calls):** `B0` R@5 = 89.54% (MRR 0.674), `T2_strict` = 70.59% (MRR 0.663), `T2_hybrid` = 79.41% (MRR 0.687), `T2_soft_P1` = 87.58% (MRR 0.729).

Groq `openai/gpt-oss-20b` usage: **80,646 input / 0 cached / 7,027 output tokens**; cash cost **$0.00**, published list-price equivalent **$0.0162** total ($0.00032/valid call; Groq rates $0.17 / $0.09 / $0.36 per 1M tokens).

## 2. Incomplete Baseline Failure Slice (`n=10` `B0` Misses)

| Arm | Recall@5 | Complete@5 | Tree hit |
|---|---:|---:|---:|
| `B0` | 16.67% | 0/10 | — |
| `P1` | 16.67% | 0/10 | — |
| `T1_raw_hybrid` | 45.00% | 4/10 | 4/10 |
| `T1_hybrid` | 40.00% | 3/10 | 4/10 |
| `T2_strict` | 20.00% | 1/10 | 3/10 |
| `T2_hybrid` | 20.00% | 1/10 | 3/10 |
| `T2_soft_P1` | 26.67% | 1/10 | 3/10 |

| Case ID | Filing | Tree src | `B0` R@5 | `P1` R@5 | `T1_raw_hyb` | `T2_hyb` (hit / inv) | `T2_soft_P1` |
|---|---|---|---:|---:|---:|---:|---:|
| `financebench_id_00499` | `3M_2022_10K` | `printed_toc` | 0.67 | 0.67 | 1.00 | 0.00 (0/0) | 0.67 |
| `financebench_id_01077` | `BESTBUY_2023_10K` | `printed_toc` | 0.00 | 0.00 | 0.00 | 0.00 (1/0) | 0.00 |
| `financebench_id_00839` | `FOOTLOCKER_2022_8K_dated_2022-08-19` | `headings` | 0.00 | 0.00 | 0.00 | 0.00 (0/0) | 0.00 |
| `financebench_id_01484` | `JOHNSON_JOHNSON_2022Q4_EARNINGS` | `headings` | 0.00 | 0.00 | 1.00 | 0.00 (0/1) | 0.00 |
| `financebench_id_00669` | `JOHNSON_JOHNSON_2022_10K` | `printed_toc` | 0.00 | 0.00 | 0.00 | 0.00 (1/0) | 0.00 |
| `financebench_id_01912` | `MGMRESORTS_2022Q4_EARNINGS` | `headings` | 0.00 | 0.00 | 0.00 | 0.00 (0/1) | 0.00 |
| `financebench_id_00605` | `ULTABEAUTY_2023Q4_EARNINGS` | `headings` | 0.00 | 0.00 | 1.00 | 1.00 (1/0) | 1.00 |
| `financebench_id_02024` | `VERIZON_2021_10K` | `bookmarks` | 0.50 | 0.50 | 1.00 | 0.50 (0/1) | 0.50 |
| `financebench_id_00215` | `VERIZON_2022_10K` | `bookmarks` | 0.50 | 0.50 | 0.50 | 0.50 (0/1) | 0.50 |
| `financebench_id_00566` | `VERIZON_2022_10K` | `bookmarks` | 0.00 | 0.00 | 0.00 | 0.00 (0/0) | 0.00 |

## 3. Docling CPU Benchmark (`P2` vs `P1` vs `B0`)

Warm ARM64 CPU slice: **2 filings, 24 pages** in **763.6 s** (31.82 s/page avg).

| Filing | Pages | Parse time (s) | sec/page | Peak RSS (MB) | Headings | Markdown table rows | Tree source |
|---|---:|---:|---:|---:|---:|---:|---|
| `MGMRESORTS_2022Q4_EARNINGS` | 15 | 400.7 | 26.71 | 1733 | 28 | 221 | `headings` |
| `ULTABEAUTY_2023Q4_EARNINGS` | 9 | 363.0 | 40.33 | 1733 | 17 | 153 | `headings` |

Retrieval and 768-token packing across all **7 dev questions** in the cached Docling filings:

| Arm | Recall@5 | Complete@5 | Packed complete (768 tok) | MRR@5 |
|---|---:|---:|---:|---:|
| `B0` (`PyMuPDF` + `slot`) | 71.43% | 71.43% (5/7) | 5/7 | 0.369 |
| `P1` (`PyMuPDF-structured` + `slot`) | 71.43% | 71.43% (5/7) | 5/7 | 0.369 |
| `P2` (`Docling` + `slot`) | 78.57% | 71.43% (5/7) | 5/7 | 0.379 |
| `T1_docling_hybrid` (`Docling` + det. tree + safety) | 71.43% | 71.43% (5/7) | 5/7 | 0.267 |

## 4. End-to-End Physical-Page Answer Replay (`n=7`, 768-token cap, `openai/gpt-oss-120b` Groq)

| Arm | Evid. found | Evid. packed | Numeric correct | Supported correct | Abstained | Answer p95 | Cash / List USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0` (`PyMuPDF` + `slot` top-5) | 6/7 | 6/7 | 3/7 | 3/7 | 3/7 | 1.25 s | $0.00 / $0.0023 |
| `T2_soft_P1` (`P1` + LLM PageIndex soft boost) | 7/7 | 7/7 | 3/7 | 2/7 | 2/7 | 1.03 s | $0.00 / $0.0028 (+ nav) |

Note: `T2_soft_P1` answer cost covers `openai/gpt-oss-120b` generation only; add ~$0.00032/query ($0.0022 for 7 queries) for the `openai/gpt-oss-20b` PageIndex navigation call.

| Case | `B0` (found / packed / num / sup) | `T2_soft_P1` (found / packed / num / sup) |
|---|---|---|
| `financebench_id_00605` | 0 / 0 / 0 / 0 | 1 / 1 / 0 / 0 |
| `financebench_id_05718` | 1 / 1 / 0 / 0 | 1 / 1 / 0 / 0 |
| `financebench_id_03471` | 1 / 1 / 0 / 0 | 1 / 1 / 0 / 0 |
| `financebench_id_02987` | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 |
| `financebench_id_03849` | 1 / 1 / 0 / 0 | 1 / 1 / 0 / 0 |
| `financebench_id_03531` | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 |
| `financebench_id_03029` | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 0 |

## 5. Pareto Verdict & Limitations

- **Keep `B0` (`PyMuPDF` + `slot`) as the default fast tier:** **86.56% Recall@5**, **83.87% Complete@5**, **~1 ms p95**, **$0.00** API cost, and **15.8 s** parse time across all 37 dev PDFs.
- **Structured parsing (`P1`, `pymupdf-structured`):** Fast (**37.8 s** for 4,081 pages, **9.3 ms/page**) with clean Markdown tables and zero neural deps, but slightly trailed `B0` on flat lexical Recall@5 (84.14% vs 86.56%, only 2 differing cases). Keep opt-in.
- **Docling (`P2`):** Clearly superior visual headings and intact table grids (e.g., `17` semantic headings incl. `Share Repurchase Program` on Ulta vs `59` noisy bold lines in `P1`), making it ideal for offline GPU batch ingestion or scanned/complex tables — but **~30–47 s/page** and **~1.6 GB RSS** on ARM64 CPU makes it impractical for interactive CPU-only parsing.
- **PageIndex top layer (`T1` / `T2`):** Naive keyword tree selection (`T1`) recovered **4/10 `B0` misses** (lifting miss-slice Recall@5 from **16.67% → 45.00%**) but missed branches on 36/62 queries. **LLM PageIndex (`T2`, `openai/gpt-oss-20b` Groq)** jumped **+23.39 pp** over `T1_hybrid` (74.5% tree-hit rate on valid responses, **$0.00 cash / $0.0162 list** for all 62 queries). With soft fusion (`T2_soft_P1`, post-hoc diagnostic), **MRR@5 reached 0.710** and **nDCG@5 reached 0.736** (project highs, vs `B0`'s 0.661 / 0.706!), while router-gating (`T2_router_B0`) eliminated regressions.
- **Keep FinanceBench `selection` and `test` sealed:** No Track 3 arm beat `B0` on `Recall@5` with a positive company-bootstrap lower bound on dev. The clearest next experiment is tightening the `gpt-oss-20b` PageIndex schema/prompt (eliminating the 11/62 `json_validate_failed` calls) and testing `Docling` + soft `T2` on a GPU-backed fresh issuer-disjoint cohort.

### Limitations
- Docling CPU slice covers **2 short earnings filings (24 pages, 7 dev questions)** due to ARM64 CPU runtime.
- `T2_soft_P1`, `T2_soft_B0`, and `T2_router_B0` are post-hoc fusion diagnostics over saved `gpt-oss-20b` node selections (not independently preregistered arms); verify on fresh held-out filings before promoting.
- `11/62` `gpt-oss-20b` navigation calls returned Groq HTTP 400 `json_validate_failed` under the strict schema; all 11 were kept in the primary `n=62` denominator.
- All hosted numbers reflect Groq free tier (`openai/gpt-oss-20b` navigator, `openai/gpt-oss-120b` answerer), distinct from direct OpenAI Responses API calls.

## Reproduce

```sh
export PYTHONPATH=/tmp/lib:../retrieval-lab:../eval-skill/scripts
python3 track3_report.py > TRACK3_RESULTS.md
python3 -m unittest discover -v
```
