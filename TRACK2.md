# Track 2: Lexical-first contextual BGE-small hybrid

Freeze `retrieval-lab` at `a1bc1ea` and `design-ai-evals-skill` at `51940b2`
before running `track2_eval.py`. FinanceBench `selection` and `test` remain
sealed. No archived result file in `results/` is modified.

## Why lexical-first top-15

Full-filing `bge-small-en-v1.5` (12 layers, 512 tokens) took `118.4 s` for a
single 160-page filing (`3M_2018_10K`, 367 passages) on this CPU host —
extrapolating to ~55 min across all 4,081 dev pages. By contrast, Track 1
`FieldBM25 + decompose` already reaches **95.43% Recall@15** in **0.96 ms**
(only 692 unique candidate pages across all 37 dev filings), so Stage 2 runs
contextual overlapping 512-token `bge-small` passage scoring exclusively on
those top-15 candidates. This also lowers cold single-PDF CLI time from
~2 min to **19.7 s** on `3M_2018_10K.pdf`.

## Components

- **Encoder**: pinned `Xenova/bge-small-en-v1.5` quantized ONNX
  (`ea104dacec62c0de699686887e3f920caeb4f3e3`, 512 tokens, CLS pooling,
  official retrieval query prefix `"Represent this sentence for searching relevant passages: "`).
- **Contextual overlapping chunking**: `split_page_contextual` normalizes text,
  keeps a 48-token overlap across adjacent chunks, and prepends each page's
  anchored structural header (up to 64 tokens) to every continuation chunk.
  Every passage is strictly capped at `<= 510` content tokens.
- **Query cleaning**: `strip_boilerplate()` removes pre- and post-question
  instruction wrappers while keeping natural sentence syntax for the neural
  encoder.

## Arms evaluated

### FinanceBench dev (62 queries, 37 filings, 14 companies)

- **structured**: Track 1 `FieldBM25` + `search_decomposed` (replayed bit-for-bit).
- **hybrid_minilm**: Track 1 `structured` (`k=20`) + archived full-filing MiniLM
  passages (`k=20`) fused with sharp weighted RRF (`k=12`, weights `1.0` / `0.35`).
- **bge_ctx_top15**: standalone contextual `bge-small-en-v1.5` MaxP reorder of
  Track 1's top-15 candidate pages (`strip_boilerplate`).
- **hybrid_bge**: Track 1 `structured` (`k=15`) + `bge_ctx_top15` fused with
  sharp weighted RRF (`k=12`, weights `1.0` / `0.45`).

### Blind FinQA transfer (768 queries, 88 unseen companies)

- **structured**: Track 1 `FieldBM25` + `search_decomposed` (replayed bit-for-bit).
- **bge_dense**: standalone `bge-small-en-v1.5` over FinQA units (`strip_boilerplate`).
- **hybrid_bge**: Track 1 `structured` (`k=20`) + `bge_dense` (`k=20`) fused with
  sharp weighted RRF (`k=12`, weights `1.0` / `0.45`).

## Reproduce

```sh
(cd ../retrieval-lab && ./fetch-bge-small.sh)
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
../.venv/bin/python track2_eval.py
PYTHONPATH=../eval-skill/scripts python3 track2_report.py > TRACK2_RESULTS.md
python3 -m unittest -v
```

## Verdict

- **FinanceBench dev (`n=62`, 14 companies):** `hybrid_bge` set new highs on
  every ranking metric — **81.18%** Recall@5, **77.42%** Complete@5, **0.676**
  MRR@5, and **0.683** nDCG@5 — with **93.01%** Pool@10 / **95.43%** Pool@15
  (vs 85.48% archived MiniLM Pool@10). Versus `focus`, it gained **+14.25 pp**
  (95% CI **+3.08 to +23.38 pp**, 15 / 44 / 3). Versus Track 1 `structured`,
  the recall delta (**+1.08 pp**, 95% CI **−1.03 to +4.31 pp**, 2 / 59 / 1)
  is inconclusive on 62 dev queries, though Complete@5 rose +3.23 pp and MRR@5
  rose +0.053. Standalone `bge_ctx_top15` hit **92.50%** on `metrics-generated`
  but fell to **41.23%** on `domain-relevant` (**65.05%** overall), confirming
  that **rank-fusing** with Stage-1 lexical beats replacing it (+16.13 pp).
- **Blind FinQA transfer (`n=768`, 88 unseen companies, zero tuning):**
  `bge_dense` jumped to **84.89%** Recall@5 (**+4.42 pp** vs MiniLM dense,
  95% CI **+2.65 to +6.27 pp**; **+12.41 pp** vs raw BM25), and `hybrid_bge`
  reached **83.14%** (**+3.76 pp** vs Track 1 `structured`, 95% CI **+2.46 to
  +5.34 pp**, 61 better / 700 tied / 7 worse; **+2.68 pp** vs MiniLM dense,
  95% CI **+0.52 to +4.93 pp**).
- **Operating recommendation:** keep Track 1 (`--arm structured`, `0.96 ms`
  p95, zero neural weights) for sub-millisecond search, and use Track 2
  (`--arm hybrid --embedder bge-small`, `48.67 ms` warm / `9.23 s` cold
  candidate encode on CPU, `2.15 MiB` dev vectors) as the higher-precision RAG
  stage once paired with an LLM generator or GPU/pre-encoded cache. FinanceBench
  `selection` and `test` remain sealed; next confirmation should run on fresh
  unseen corpora (`Linq-AI-Research/FinDER` and `kensho/DocFinQA`).
