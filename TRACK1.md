# Track 1: Structured lexical ablation and blind FinQA transfer

Freeze `retrieval-lab` at `8a9bc2d` and `design-ai-evals-skill` at `51940b2`
before running `track1_eval.py`. FinanceBench `selection` and `test` remain
sealed. No archived result file in `results/` is modified.

## Single-variable ablation arms

- **raw**: baseline unigram BM25 over extracted pages / units with raw question.
- **focus**: prior winning regex query replacement over unigram BM25.
- **dual** (Exp 1): boilerplate-stripped `clean_raw` fused with `focus` via
  weighted sharp RRF (`k=12`, `raw_weight=0.4`) on plain unigram BM25.
- **decompose** (Exp 2): multi-statement sub-query decomposition (`IS`, `BS`,
  `CF`) fused with concept-enriched `clean_raw` via sharp RRF (`k=12`,
  `raw_weight=0.45`) on plain unigram BM25.
- **structured** (Exp 3): `FieldBM25` (de-hyphenation and kerning normalization,
  anchored header field `header_weight=0.6`, plural folding, clause-bounded
  financial bigrams `bigram_weight=1.25`) combined with `decompose`.

## Evaluation protocol

1. **FinanceBench dev** (62 queries, 37 filings, 14 companies): validates
   `contract.json`, replays archived `raw` and `focus` rankings bit-for-bit,
   records build time and `pickle` protocol-5 index size once per filing, and
   times warm search via the median of 11 trials per query after one warmup.
2. **FinQA blind external transfer** (768 queries, 88 unseen companies outside
   FinanceBench tickers): reuses the exact SHA-256-verified loader from
   `fusion.py` with zero parameter tuning after seeing FinQA results, replays
   archived `raw` and `focus` rankings bit-for-bit, and times warm search via
   the median of 3 trials per query after one warmup.
3. Guardrails: valid physical/unit IDs, intact coverage and completeness,
   paired company-cluster bootstrap 95% intervals (10,000 draws, seed 42), and
   `p95 <= 2× raw` BM25 on dev.

## Reproduce

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
../.venv/bin/python track1_eval.py
PYTHONPATH=../eval-skill/scripts python3 track1_report.py > TRACK1_RESULTS.md
python3 -m unittest -v
```

## Verdict

On FinanceBench dev (`n=62`, 14 companies), `structured` reached **80.11%**
Recall@5 and **74.19%** Complete@5 at **0.960 ms** p95 (`0.87×` `raw` p95,
passing the `<= 2×` latency guardrail). It beat `focus` by **+13.17 pp**
(95% CI **+1.02 to +22.81 pp**, 13 better / 46 tied / 3 worse) and `raw` by
**+38.98 pp** (95% CI **+20.43 to +59.93 pp**), outperforming archived
whole-page MiniLM RRF (75.00%, 40.34 ms) and passage fusion (74.19%, 53.29 ms)
with zero neural inference. On `FieldBM25`, build cost rose from 1.76 s /
6.94 MiB to 9.14 s / 31.73 MiB across 37 filings.

On blind FinQA transfer (`n=768`, 88 unseen companies, zero tuning), all three
Track 1 arms reversed `focus`'s negative transfer (`69.69%` vs `72.48%` `raw`):
`dual` reached **80.18%** (**+7.70 pp** vs `raw`, 95% CI **+4.97 to +10.37 pp**),
`decompose` **80.05%** (**+7.57 pp**), and `structured` **79.38%**
(**+6.90 pp**, 95% CI **+4.17 to +9.48 pp**, best MRR@5 at **0.718** and
nDCG@5 at **0.692**, at **0.200 ms** p95 vs **32.04 ms** for archived MiniLM
dense at 80.47%).

## Caveats and next confirmation

The 62 FinanceBench dev queries informed earlier rounds as well as this
design, so dev improvements alone do not warrant changing the global CLI
default. Keep `--arm bm25 --policy raw` as the default for general PDFs and
use `--arm structured` explicitly until confirmed on fresh, unseen SEC filings.
FinQA tests transfer to short single-page sentences and table rows rather than
multi-page PDF filings, so interpret its numbers separately from PDF page
retrieval.
