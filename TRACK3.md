# Track 3: Improved PDF Parsing and PageIndex Top-Layer Navigation

This protocol isolates two architectural upgrades proposed in [PLAN.md](https://github.com/barreag/retrieval-lab/blob/main/PLAN.md):
1. **Improved parsing** (`pymupdf-structured` coordinate tables + visual headings, and `Docling` neural layout/table parsing with `TableFormerMode.FAST`).
2. **PageIndex top-layer tree navigation** (automatic zero-LLM hierarchy over bookmarks, printed Table of Contents, or heading/layout fallback, navigated either deterministically or by an LLM navigator).

FinanceBench `selection` and `test` splits stay **strictly sealed**. All experiments below run on `dev` (and the predeclared Docling CPU slice) and must pass paired company-clustered bootstrap checks and cost/latency Pareto review before any promotion.

## Frozen Baseline Scorecard (`B0`)

Measured from committed archives (`results/router_dev.jsonl`, `results/answer_v2_dev.jsonl`, `results/answer_v2_dev_groq.jsonl`). Never mutated.

| Cohort | Baseline (`B0`) | Recall@5 | Complete@5 | MRR@5 | nDCG@5 | Warm p95 | Parse / API Cost |
|---|---|---:|---:|---:|---:|---:|---:|
| FinanceBench `dev` (`n=62`, 37 PDFs, 4,081 pages, 14 companies) | `PyMuPDF` raw + `slot` | **86.56%** | **83.87%** (52/62) | **0.661** | **0.706** | **1.10 ms** | 15.78 s parse / $0.00 |
| Incomplete `slot` miss slice (`n=10`, 9 PDFs) | `PyMuPDF` raw + `slot` | **16.67%** | **0.00%** (0/10) | **0.150** | **0.130** | — | $0.00 |
| Answer physical-page cohort (`n=7`, 900 pages) | `PyMuPDF` + `slot` top-5 + row-aware packer @ 768 tok | **85.71%** | **6/7** | **0.743** | **0.752** | 1.25 s (Groq) / 93.06 s (Qwen3-4B) | Packed 6/7 · `gpt-oss-120b` **3/7** num, **3/7** sup ($0.0023 list) · `Qwen3-4B` **2/7** num, **1/7** sup |

The 10 incomplete `slot` dev cases are: `00499` (`3M_2022_10K`), `01077` (`BESTBUY_2023_10K`), `00839` (`FOOTLOCKER_2022_8K_dated_2022-08-19`), `01484` (`JOHNSON_JOHNSON_2022Q4_EARNINGS`), `00669` (`JOHNSON_JOHNSON_2022_10K`), `01912` (`MGMRESORTS_2022Q4_EARNINGS`), `00605` (`ULTABEAUTY_2023Q4_EARNINGS`), `02024` (`VERIZON_2021_10K`), `00215` & `00566` (`VERIZON_2022_10K`).

## Single-Variable Experiment Arms

| Arm | Parser | Top-Layer Navigation | Whole-Filing Safety Net | Question Isolated |
|---|---|---|---|---|
| `B0` | `PyMuPDF` raw | None | `slot` | Frozen baseline (bit-for-bit parity check) |
| `P1` | `PyMuPDF-structured` (layout rows, coordinate Markdown tables, visual headings) | None | `slot` | Structured parsing alone (`n=62`) |
| `P2` | `Docling` (`do_ocr=False`, `TableFormerMode.FAST`) | None | `slot` | Neural layout/table parsing (timed PDF slice) |
| `T1_raw_hybrid` | `PyMuPDF` raw | Deterministic PageIndex tree | `slot` (hybrid RRF) | Tree layer alone on original parser (`n=62`) |
| `T1_strict` | `PyMuPDF-structured` | Deterministic PageIndex tree | None (branch-only) | Strict chapter pruning risk (`n=62`) |
| `T1_hybrid` | `PyMuPDF-structured` | Deterministic PageIndex tree | `slot` (hybrid RRF) | Zero-LLM `P1` + PageIndex top layer (`n=62`) |
| `T2_strict` | `PyMuPDF-structured` | LLM PageIndex (`openai/gpt-oss-20b` on Groq) | None (branch-only) | LLM tree navigation alone (`n=62`) |
| `T2_hybrid` | `PyMuPDF-structured` | LLM PageIndex (`openai/gpt-oss-20b` on Groq) | `slot` (hybrid RRF) | LLM PageIndex + lexical safety net (`n=62`) |

### Docling CPU Slice Rule (decided from timed 9-page smoke benchmark)

- If `ULTABEAUTY_2023Q4_EARNINGS.pdf` (9 pages) parses in `<= 1.5 s/page`, run Docling across the 7 answer-dev PDFs (900 pages) + 4 short miss filings.
- Otherwise, run Docling across the predeclared **5-filing CPU slice (154 pages)**: `ULTABEAUTY_2023Q4_EARNINGS` (9p), `MGMRESORTS_2022Q4_EARNINGS` (15p), `JOHNSON_JOHNSON_2022Q4_EARNINGS` (24p), `FOOTLOCKER_2022_8K_dated_2022-08-19` (31p), and `BESTBUY_2023_10K` (75p), comparing `B0` vs `P1` vs `P2` head-to-head on every dev question in those filings.
- *Runtime cap adjustment:* The cold 9-page smoke benchmark measured `419.28 s` (`46.59 s/page` incl. first weight download, `1,578.8 MB` peak RSS). Based on measured warm ARM64 CPU throughput (~27–40 s/page), the active Docling benchmark is capped at the first **2 short miss filings (24 pages, 7 dev questions incl. 2 `B0` misses)**: `ULTABEAUTY_2023Q4_EARNINGS` (9p) and `MGMRESORTS_2022Q4_EARNINGS` (15p).

### End-to-End Answer Replay (`n=7` physical-page cohort)

Compare the strongest Track 3 parsing+tree arm against `B0` under the exact same 768-token row-aware packer (`excerpts.py`), `SCHEMA_V2`, and `openai/gpt-oss-120b` on Groq (`$0.00` free-tier cash; list-price equivalent reported separately).

## Promotion Criteria

- Primary KPI: `Recall@5` and `Complete@5` (plus citation-supported accuracy on `n=7`).
- Uncertainty: paired company-clustered bootstrap 95% CI (10,000 draws, seed 42, 14 companies).
- Report Pareto trade-offs: one-time parse/tree build time, warm query latency (p50/p95), peak RAM, and `$0` cash vs list-price USD per query.
- Keep `selection` and `test` sealed unless a candidate shows clear improvement on `dev` without regressions that invalidate promotion.
