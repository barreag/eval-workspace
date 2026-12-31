# Multi-statement slot reservation and runtime router protocol

Uses `evaldesign.hitl` (`runtime_risk`, `fit`, `report`, `decide`) from
`design-ai-evals-skill` at `51940b2` and `retrieval-lab` at `dd57044`.
FinanceBench `selection` and `test` remain sealed. No archived files in
`results/` are modified.

## Components

1. **Slot-reserved multi-statement resolver (`--arm slot`):** when a query
   decomposes into `>= 2` financial statements (`IS`, `BS`, `CF`), allocates
   top-`k` slots round-robin across per-statement rankings (each lightly fused
   with `enriched_raw`, `raw_weight=0.25`, `k=12`) so no statement can starve
   another. Single-statement queries delegate identically to Track 1
   `search_decomposed`.
2. **Runtime router (`--arm routed`):** uses only normalized `[0, 1]` runtime
   signals (`judgment`, `flat_margin`, `low_top1`, `no_stmt`, `multi_stmt`,
   and optional `low_overlap` against neural candidates). Fails safe to
   `"escalate"` on missing scores, hard rules, infeasible thresholds, or stale
   policy versions.

## Experiments

- **Part A (FinanceBench dev, `n=62`):** compare `slot` vs `structured` (replayed
  bit-for-bit vs `results/track1_dev.jsonl`), then fit Gate B (post-slot-reserved
  → Tier 3 escalation) via `hitl.fit()` across `max_escaped_error in {0.05, 0.08, 0.10}`.
- **Part B (Cross-domain shift check):** apply FinanceBench-fitted Gate A
  (`T1_WEIGHTS`) blind to all 768 FinQA queries via `hitl.report()` to test
  whether wording-dependent signals transfer.
- **Part C (Blind disjoint-company FinQA validation):** split 88 unseen FinQA
  companies deterministically into 44 fit / 44 blind-test companies (enforced
  by `hitl.report()`), check `slot` vs `structured` for regressions, and measure
  executed `Gate A` (`Tier 1 → Tier 2 BGE`) and `Gate B` (`hybrid_bge → Tier 3`)
  curves using domain-agnostic signals.

## Reproduce

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
../.venv/bin/python router_eval.py
PYTHONPATH=../eval-skill/scripts python3 router_report.py > ROUTER_RESULTS.md
python3 -m unittest -v
```

## Verdict

- **Slot reservation (`--arm slot`) is a clear fast-tier win:** on FinanceBench
  dev (`n=62`), round-robin slot allocation raised Recall@5 from `80.11%` to
  **86.56%** (**+6.45 pp**, 95% CI **+1.82 to +13.46 pp**, **6 / 56 / 0** — zero
  regressions!), Complete@5 from `74.19%` to **83.87%**, and MRR@5 from `0.623`
  to **0.661**, while keeping p95 at **1.096 ms** (`1.00×` archived `raw` p95,
  passing `<= 2×`). On the 11 multi-statement queries, Recall@5 jumped from
  `56.06%` to **92.42%**. On all 768 blind FinQA queries, `slot` matched
  `structured` identically (**+0.00 pp**, `0 / 768 / 0`).
- **Pre-retrieval Gate B isolates most of the remaining 10 hard cases on dev:**
  at `max_escaped_error=5%`, `evaldesign.hitl.fit` chose threshold `0.769`,
  escalating **19/62 (30.65%)** to catch **8/10 (80.0%)** misses with a
  **4.65%** escaped error rate (simulated R@5 **95.48%** at 90% Tier-3
  accuracy, **96.77%** oracle).
- **Thresholds do NOT transfer blindly across domains:** applying dev-fitted
  `T1_WEIGHTS` (`judgment`-heavy) to FinQA escalated only **0.78% (6/768)**
  because FinQA lacks analytical wording. Refitting domain-agnostic signals
  (`flat_margin + low_top1`, `flat_margin + low_overlap`) on 44 FinQA companies
  and testing blind on 44 disjoint companies delivered clean Pareto gains:
  Gate A routed **21.3%** to BGE for `+1.11 pp` at **0.27 ms p50** (vs
  `19.3 ms` at 53% esc. and `23.8 ms` at 100%); Gate B achieved **43.55%**
  escalation precision at `17.2%` review load (**1.53×** base error `28.53%`).
- **Caveat:** FinanceBench `selection` and `test` remain sealed; keep the CLI
  default unchanged until confirmed on fresh multi-page SEC filings (`FinDER`
  / `DocFinQA`).

## Runtime parity update

The tables above describe the historical router experiment. Its FinanceBench
Gate B combined slot outcomes with semantic overlap from a previously archived
candidate pool. The CLI cannot use that estimate as a calibrated guarantee.
The [paired answer experiment](ANSWER_EVAL.md) calls the CLI's shared
`router.route_query` implementation and evaluates the existing lexical gate
against actual top-five and top-15 answers. It reports the frozen policy's
observed outcomes without fitting another threshold on the fresh cases.
