# End-to-End Financial Retrieval & Grounded Answer Case Study

This case study documents a disciplined, measurement-first loop across `retrieval-lab` and `eval-workspace`: isolating why strong retrieval still produced **0% grounded answer accuracy**, fixing the weakest layers, and validating the intervention on fresh, issuer-disjoint data.

## Executive Summary

| Stage | Benchmark | Key Result | Outcome |
|---|---|---|---|
| Retrieval baseline | FinanceBench dev / test (raw BM25) | 41.13% / 36.54% Recall@5 | Baseline |
| Query focus | FinanceBench blind test (`focus` vs `raw`) | 65.38% vs 36.54% (**+28.85 pp**) | Promoted (opt-in) |
| Slot-reserved lexical | FinanceBench dev (n=62) | **86.56% Recall@5**, 83.87% Complete, 1.10 ms p95 | Strongest lexical tier |
| End-to-end v1 (`Qwen2.5-0.5B`) | 20 fresh full filings / 7 dev pages | **0/8** / **0/7** supported correct | Diagnosed failure |
| 3-way isolation (`gpt-oss-120b` Groq) | 3 reviewed dev cases (`gold` / `retrieved` / `packed`) | 2/3 supported in all 3 arms; **71–81% fewer input tokens** | Capacity bottleneck confirmed |
| Held-out packer check (`gpt-oss-120b` Groq) | 8 unseen FinRank issuers (`legacy` → `packed`) | Complete 5/8 → **6/8**, Supported 4/8 → **5/8**, Wrong 1/8 → **0/8** | Packer validated |
| Top-5 vs top-15 (`gpt-oss-120b` Groq) | 20 fresh filings / 7 dev pages | Fresh supported **2/8 → 2/8** (numeric 6/20 → 7/20); Dev **3/7 → 3/7** | See verdict below |

> **Provider attribution:** All hosted measurements below ran **OpenAI `gpt-oss-120b` on Groq's free tier** (distinct from the direct OpenAI Responses API using `gpt-5.4-mini-2026-03-17`, which is implemented and offline-tested in `case_study_eval.py`). Total Groq cash spend was **$0.00** across 83 unique requests (**$0.0310** at published token list prices).

## 1. Failure Isolation: Gold vs. Retrieved vs. Packed

To separate retrieval, packing, and reasoning errors, the three reviewed FinanceBench development cases were run through identical questions, JSON schemas, and binary citation graders under three evidence conditions:

- **Gold:** Only the annotated rows/sentences with local headers (75–148 tokens).
- **Retrieved:** Complete raw text of the top-5 ranked physical pages (3,260–5,557 tokens).
- **Packed:** Row-aware excerpts from those same top-5 pages capped at 768 evidence tokens.

### Provider summary (3 reviewed cases)

| Model (Provider) | Condition | Complete evidence | Numeric correct | Supported correct | Abstained | Median input tok | p95 latency | Cash / List USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (local CPU) | gold | 3/3 | 1/3 | 0/3 | 1/3 | 233 | 28.01 s | $0.00 / $0.0000 |
| Qwen2.5-0.5B (local CPU) | retrieved | 2/3 | 0/3 | 0/3 | 3/3 | 3859 | 271.10 s | $0.00 / $0.0000 |
| Qwen2.5-0.5B (local CPU) | packed | 2/3 | 0/3 | 0/3 | 2/3 | 914 | 87.97 s | $0.00 / $0.0000 |
| OpenAI gpt-oss-120b (Groq) | gold | 3/3 | 2/3 | 2/3 | 1/3 | 391 | 1.30 s | $0.00 / $0.0005 |
| OpenAI gpt-oss-120b (Groq) | retrieved | 2/3 | 2/3 | 2/3 | 1/3 | 3492 | 1.36 s | $0.00 / $0.0040 |
| OpenAI gpt-oss-120b (Groq) | packed | 2/3 | 2/3 | 2/3 | 1/3 | 1005 | 1.97 s | $0.00 / $0.0012 |

### Case-by-case isolation trace

| Case | Condition | Evid. complete | Qwen2.5-0.5B (answer / status) | gpt-oss-120b Groq (answer / status) | Groq in tok | Groq list USD |
|---|---|---:|---|---|---:|---:|
| Ulta Beauty Q4 buyback % (`00605`) | gold | yes | `MISSING_EVIDENCE` (Abstained) | `MISSING_EVIDENCE` (Abstained) | 391 | $0.00018 |
| Ulta Beauty Q4 buyback % (`00605`) | retrieved | no | `MISSING_EVIDENCE` (Abstained) | `MISSING_EVIDENCE` (Abstained) | 2,953 | $0.00106 |
| Ulta Beauty Q4 buyback % (`00605`) | packed | no | `MISSING_EVIDENCE` (Abstained) | `MISSING_EVIDENCE` (Abstained) | 983 | $0.00040 |
| Activision FY2019 fixed asset turnover (`02987`) | gold | yes | `2.44` (Wrong value) | `24.26` (Supported pass) | 476 | $0.00020 |
| Activision FY2019 fixed asset turnover (`02987`) | retrieved | yes | `MISSING_EVIDENCE` (Abstained) | `24.26` (Supported pass) | 3,492 | $0.00124 |
| Activision FY2019 fixed asset turnover (`02987`) | packed | yes | `MISSING_EVIDENCE` (Abstained) | `24.26` (Supported pass) | 1,022 | $0.00042 |
| 3M FY2018 capex ($M) (`03029`) | gold | yes | `1,577` (Right value, bad cite) | `1577` (Supported pass) | 381 | $0.00014 |
| 3M FY2018 capex ($M) (`03029`) | retrieved | yes | `MISSING_EVIDENCE` (Abstained) | `1577` (Supported pass) | 5,241 | $0.00175 |
| 3M FY2018 capex ($M) (`03029`) | packed | yes | `1,700` (Wrong value) | `1577` (Supported pass) | 1,005 | $0.00036 |

### Diagnosis

1. **Answer-model capacity was the dominant bottleneck.** On Activision (`02987`) and 3M (`03029`), `gpt-oss-120b` produced supported correct answers in **all three conditions** (`gold`, `retrieved`, and `packed`), whereas `Qwen2.5-0.5B` failed even with clean `gold` excerpts (and `Qwen3-4B` later got 3M's value right but over-cited an extra page; Activision's arithmetic wrong).
2. **Row-aware packing preserved accuracy at a fraction of the tokens.** Comparing `packed` to raw `retrieved` pages under `gpt-oss-120b` kept both `02987` and `03029` at 100% supported accuracy while cutting input tokens by **70.7%** on Activision (3,492 → 1,022) and **80.8%** on 3M (5,241 → 1,005), reducing list-price cost by **65.9%** and **79.2%** respectively.
3. **Ulta Beauty (`00605`) exposed both a top-5 retrieval miss and an upstream fiscal-year mismatch.** Page 2 falls outside the top-5 pool (making `retrieved` and `packed` incomplete), and even in the `gold` arm FinanceBench asks about `FY 2023` while the cited 10-K text reads `fiscal 2022`. `gpt-oss-120b` faithfully abstained (`MISSING_EVIDENCE`) in all three arms rather than fabricating across mismatched fiscal labels.

## 2. Stronger Model & Candidate-Budget Comparison (`Top-5` vs. `Top-15`)

All three generators were evaluated on the exact same 20 fresh DocFinQA full-filing questions (20 companies outside FinanceBench and FinQA dev; **8/20** with full-filing label alignment for citation scoring) and 7 FinanceBench development physical-page questions under the same **768-token evidence cap**. Note that `Qwen2.5-0.5B` used the legacy fixed-window packer and v1 prompt, while `Qwen3-4B` and `gpt-oss-120b` share the exact frozen row-aware packets and `SCHEMA_V2` numeric contract.

| Cohort | Model (Packer) | Pool | Evid. found | Evid. packed | Numeric | Supported | Abstained | Controls abst. | p95 latency | Cash / List USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fresh (n=20) | Qwen2.5-0.5B (legacy) | top-5 | 6/20 | 3/20 | 0/20 | 0/8 | 2/20 | 3/4 | 26.83 s | $0.00 / $0.0000 |
| Fresh (n=20) | Qwen2.5-0.5B (legacy) | top-15 | 7/20 | 3/20 | 0/20 | 0/8 | 4/20 | 3/4 | 29.83 s | $0.00 / $0.0000 |
| Fresh (n=20) | Qwen3-4B (row-aware) | top-5 | 6/20 | 5/20 | 6/20 | 3/8 | 3/20 | 4/4 | 83.69 s | $0.00 / $0.0000 |
| Fresh (n=20) | Qwen3-4B (row-aware) | top-15 | 7/20 | 4/20 | 7/20 | 3/8 | 3/20 | 4/4 | 123.62 s | $0.00 / $0.0000 |
| Fresh (n=20) | gpt-oss-120b Groq (row-aware) | top-5 | 6/20 | 5/20 | 6/20 | 2/8 | 7/20 | 4/4 | 1.59 s | $0.00 / $0.0067 |
| Fresh (n=20) | gpt-oss-120b Groq (row-aware) | top-15 | 7/20 | 4/20 | 7/20 | 2/8 | 6/20 | 4/4 | 2.05 s | $0.00 / $0.0075 |
| Dev pages (n=7) | Qwen2.5-0.5B (legacy) | top-5 | 6/7 | 5/7 | 1/7 | 0/7 | 5/7 | — | 26.21 s | $0.00 / $0.0000 |
| Dev pages (n=7) | Qwen2.5-0.5B (legacy) | top-15 | 7/7 | 3/7 | 0/7 | 0/7 | 4/7 | — | 29.43 s | $0.00 / $0.0000 |
| Dev pages (n=7) | Qwen3-4B (row-aware) | top-5 | 6/7 | 6/7 | 2/7 | 1/7 | 0/7 | — | 93.06 s | $0.00 / $0.0000 |
| Dev pages (n=7) | Qwen3-4B (row-aware) | top-15 | 7/7 | 6/7 | 3/7 | 1/7 | 0/7 | — | 92.01 s | $0.00 / $0.0000 |
| Dev pages (n=7) | gpt-oss-120b Groq (row-aware) | top-5 | 6/7 | 6/7 | 3/7 | 3/7 | 3/7 | — | 1.25 s | $0.00 / $0.0023 |
| Dev pages (n=7) | gpt-oss-120b Groq (row-aware) | top-15 | 7/7 | 6/7 | 3/7 | 3/7 | 3/7 | — | 1.73 s | $0.00 / $0.0024 |

**Paired `top-15` vs `top-5` company-bootstrap deltas (better / tied / worse):**

- Fresh, Qwen3-4B (numeric, n=20): +5.0 pp (95% CI +0.0 to +15.0 pp; 1/19/0)
- Fresh, gpt-oss-120b Groq (numeric, n=20): +5.0 pp (95% CI +0.0 to +15.0 pp; 1/19/0)
- Fresh, gpt-oss-120b Groq (supported, n=8 aligned): +0.0 pp (0/8/0)
- Dev pages, Qwen3-4B (numeric, n=7): +14.3 pp (95% CI +0.0 to +42.9 pp; 1/6/0)
- Dev pages, gpt-oss-120b Groq (numeric, n=7): +0.0 pp (0/7/0)
- Dev pages, gpt-oss-120b Groq (supported, n=7): +0.0 pp (0/7/0)

**Candidate-budget verdict:** **Keep `top-5` as the default.** Even with `gpt-oss-120b` and row-aware packing, widening the pool to `top-15` did not deliver a consistent grounded-accuracy gain (fresh numeric 6/20 → 7/20, fresh supported 2/8 → 2/8; dev numeric 3/7 → 3/7, dev supported 3/7 → 3/7). The core packing improvement delivered value at `top-5` without needing wider candidate pools.

Groq `answer_v2` deduplicated API usage: **44 fresh calls** ($0.0148 list equivalent; 39,615 in / 12,288 cached / 5,259 out tokens) and **14 dev calls** ($0.0047 list equivalent; 14,104 in / 5,376 cached / 1,344 out tokens). Cash cost on Groq's free tier was **$0.00**.

Note: The single `gpt-oss-120b` format failure on fresh `top-5` was `MKTX/2004/page_99.pdf-3` (a two-year question where Groq returned HTTP 400 `json_validate_failed` because `w` exceeded 36 characters and `a` carried two values under the frozen single-scalar schema); it was recorded verbatim as `invalid=True` (`raw=""`, zero credit) without relaxing the schema.

## 3. Held-Out Issuer Validation (`8` Unseen FinRank Issuers)

To validate the row-aware excerpt packer independently of all FinanceBench, FinQA, and DocFinQA companies, eight pinned [FinRank](https://github.com/datanxt/FinRank) quantitative lookups from eight unseen issuers were frozen in `finrank_holdout.json` before any inference. Both `legacy` (fixed-window) and `packed` (row-aware) arms used the exact same top-5 ranked passages and 768-token budget.

### Summary across 8 unseen issuers

| Model (Provider) | Packer | Complete evidence | Numeric correct | Supported correct | Abstained | Wrong value | Median in tok | p95 latency | Cash / List USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B (local CPU) | legacy (fixed window) | 5/8 | 0/8 | 0/8 | 8/8 | 0/8 | 904 | 26.19 s | $0.00 / $0.0000 |
| Qwen2.5-0.5B (local CPU) | packed (row-aware) | 6/8 | 2/8 | 0/8 | 5/8 | 1/8 | 861 | 28.36 s | $0.00 / $0.0000 |
| OpenAI gpt-oss-120b (Groq) | legacy (fixed window) | 5/8 | 4/8 | 4/8 | 3/8 | 1/8 | 994 | 1.20 s | $0.00 / $0.0030 |
| OpenAI gpt-oss-120b (Groq) | packed (row-aware) | 6/8 | 5/8 | 5/8 | 3/8 | 0/8 | 937 | 1.99 s | $0.00 / $0.0027 |

### Per-issuer breakdown

| Issuer | Target | Complete (leg → pack) | Qwen2.5-0.5B (leg → pack) | gpt-oss-120b Groq (leg → pack) |
|---|---|---|---|---|
| AMGN | `63557121` (securities) | no → no | `MISSING_EVIDENCE` (Abstained) → `2,396,006` (Wrong value) | `111,042,139` (Wrong value) → `MISSING_EVIDENCE` (Abstained) |
| COP | `13620` (millions of US dollars) | yes → yes | `MISSING_EVIDENCE` (Abstained) → `MISSING_EVIDENCE` (Abstained) | `MISSING_EVIDENCE` (Abstained) → `MISSING_EVIDENCE` (Abstained) |
| CTRA | `291` (millions of US dollars) | no → no | `MISSING_EVIDENCE` (Abstained) → `MISSING_EVIDENCE` (Abstained) | `MISSING_EVIDENCE` (Abstained) → `MISSING_EVIDENCE` (Abstained) |
| EPD | `586` (millions of US dollars) | yes → yes | `MISSING_EVIDENCE` (Abstained) → `MISSING_EVIDENCE` (Abstained) | `586` (Supported pass) → `586` (Supported pass) |
| GM | `2.6%` (percent) | yes → yes | `MISSING_EVIDENCE` (Abstained) → `MISSING_EVIDENCE` (Abstained) | `2.6%` (Supported pass) → `2.6%` (Supported pass) |
| KMI | `26.05` (MBbl/d) | yes → yes | `MISSING_EVIDENCE` (Abstained) → `MISSING_EVIDENCE` (Abstained) | `26.05` (Supported pass) → `26.05` (Supported pass) |
| WMB | `323` (millions of US dollars) | no → yes | `MISSING_EVIDENCE` (Abstained) → `323` (Right value, bad cite) | `MISSING_EVIDENCE` (Abstained) → `323` (Supported pass) |
| XOM | `4333` (MBOED) | yes → yes | `MISSING_EVIDENCE` (Abstained) → `4,333` (Right value, bad cite) | `4333` (Supported pass) → `4333` (Supported pass) |

### Key mechanisms observed on held-out issuers

- **WMB (`$323M` ARO Trust investments):** Fixed-window `legacy` packing split the Note 8 fair-value table, causing `gpt-oss-120b` to abstain (`MISSING_EVIDENCE`). Row-aware `packed` preserved the intact `ARO Trust investments - Transco | $ | 323` row with its header, turning it into a **supported pass**.
- **AMGN (`63,557,121` securities):** When the gold passage was absent from both packets, `legacy` led `gpt-oss-120b` to output a wrong number (`111,042,139`), whereas `packed` produced a clean **abstention** (`MISSING_EVIDENCE`), reducing wrong answers from **1/8 → 0/8**.
- **COP (`$13,620M` revenue):** Both packers included `13,620`, yet `gpt-oss-120b` faithfully abstained in both arms because FinRank's question asked for `June 30, 2025` while the underlying table header read `2024`.
- **CTRA (`$291M` current ARO):** Both packers missed the gold line inside the 768-token cap, and `gpt-oss-120b` cleanly abstained in both arms.
- **Local `Qwen2.5-0.5B` citation gap:** Row-aware packing raised `Qwen2.5-0.5B` numeric hits from **0/8 → 2/8** (`WMB` = `323`, `XOM` = `4,333`), confirming the values became easier to locate, but both still failed citation checks (`[32, 29, 32, 29]` out-of-range IDs and `[]` respectively).

## 4. Engineering Hardening, Companion Fix & Limitations

- **Reproducible environments & CI:** `retrieval-lab` pins CPU dependencies with hashes in `requirements-cpu.lock` (`4549430`) and runs model-free GitHub Actions CI. `eval-workspace` runs pinned offline CI auditing frozen traces, checksums, and graders without downloading models or calling paid APIs.
- **Credential hygiene:** `.gitignore` blocks `.env*`, `.secrets/`, `secrets/`, `*.key`, and `*.pem`. Hosted calls pass the bearer header via stdin (`curl --header @-`) so API keys never appear in process arguments, logs, or committed traces. Local `served_model` records model names rather than host filesystem paths.
- **Companion repository fix:** Fixed evidence-confidence discovery-order dependence in `supply-chain-kg` (`c671562`) without creating any additional repository.

### Limitations
- **Small samples:** `n=3` diagnostic cases, `n=8` FinRank held-out issuers, `n=20` fresh DocFinQA full filings (only `8/20` fully label-aligned for citation checks), and `n=7` FinanceBench dev physical pages. Intervals are wide and results are not sufficient on their own for a production deployment gate.
- **Curated pools vs. open filings:** FinRank mixes labeled passages with curated hard negatives rather than full-PDF extraction.
- **Source-fragment citation checks:** Binary string/page checks verify provenance overlap but do not certify semantic entailment.
- **Host latency & provider distinction:** Local timings reflect CPU-only `llama.cpp` inference on a shared container; hosted results reflect `openai/gpt-oss-120b` on Groq free tier rather than the direct OpenAI Responses API (`gpt-5.4-mini-2026-03-17`).
- **Upstream label quirks:** Two observed abstentions (`00605` Ulta and `COP`) reflect year-label mismatches between benchmark questions and the underlying filing text.

## Reproduce

See [CASE_STUDY_PROTOCOL.md](CASE_STUDY_PROTOCOL.md) for pinned data checksums and provider commands, [ANSWER_V2.md](ANSWER_V2.md) for the row-aware packet protocol, and [ANSWER_V2_RESULTS.md](ANSWER_V2_RESULTS.md) for detailed top-5 vs. top-15 tables.

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
python3 answer_v2_report.py > ANSWER_V2_RESULTS.md
python3 case_study_report.py > CASE_STUDY.md
python3 -m unittest discover -v
```
