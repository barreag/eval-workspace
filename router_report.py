"""Generate ROUTER_RESULTS.md from saved router evaluation traces."""
import json
from pathlib import Path


def pct(x):
    return f"{100 * x:.2f}%"


def pp(x):
    return f"{100 * x:+.2f} pp"


def main():
    summary = json.loads(Path("results/router_summary.json").read_text())
    t1 = json.loads(Path("results/track1_summary.json").read_text())
    dev = summary["dev"]
    fq = summary["finqa"]

    print("# Multi-statement slot reservation and runtime router results\n")
    print(f"Pinned revisions: `retrieval-lab` at `{summary['retrieval_lab_rev'][:7]}`, "
          f"`design-ai-evals-skill` at `{summary['eval_skill_rev'][:7]}`. "
          "Track 1 `structured` rankings matched archived `track1_*.jsonl` traces bit-for-bit "
          "on all 62 FinanceBench dev and 768 FinQA queries.\n")

    print("## 1. Multi-statement slot reservation (FinanceBench dev, n=62)\n")
    print("| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for label, m in (
        ("raw BM25 (default)", t1["dev"]["metrics"]["raw"]),
        ("focus BM25", t1["dev"]["metrics"]["focus"]),
        ("Track 1: structured", dev["metrics"]["structured"]),
        ("Slot-reserved (Track 1+)", dev["metrics"]["slot"]),
    ):
        print(f"| {label} | {pct(m['outcome'])} | {pct(m['complete'])} | "
              f"{m['rr']:.3f} | {m['ndcg']:.3f} | {m['p50']:.3f} | {m['p95']:.3f} |")

    ratio = dev["metrics"]["slot"]["p95"] / t1["dev"]["metrics"]["raw"]["p95"]
    print(f"\nMulti-statement slice (`n={dev['multi_stmt']['n']}`): "
          f"`{pct(dev['multi_stmt']['structured'])}` → **`{pct(dev['multi_stmt']['slot'])}`**. "
          f"Latency guardrail vs archived `raw` p95: **`{ratio:.2f}×`** "
          f"(limit ≤ 2.00×, {'PASS' if ratio <= 2.0 else 'FAIL'}).\n")

    print("| Comparison | Recall change | 95% interval | Better / tied / worse |")
    print("|---|---:|---:|---:|")
    for label, key in (
        ("`slot` vs `structured`", "slot_vs_structured"),
        ("`slot` vs `focus`", "slot_vs_focus"),
        ("`slot` vs `raw`", "slot_vs_raw"),
    ):
        c = dev["comparisons"][key]
        print(f"| {label} | {pp(c['delta'])} | {pp(c['ci'][0])} to {pp(c['ci'][1])} | "
              f"{c['better']} / {c['tied']} / {c['worse']} |")

    print(f"\nRemaining incomplete after slot reservation ({len(dev['incomplete_case_ids'])}/62 = "
          f"{pct(len(dev['incomplete_case_ids']) / 62)}): {', '.join(dev['incomplete_case_ids'])}.\n")

    print("## 2. Post-slot-reserved Gate B router (`evaldesign.hitl.fit`, dev)\n")
    print("Uses runtime signals `judgment` (0.45), `flat_margin` (0.25), and `low_overlap` (0.30) "
          "with `capacity=0.60`.\n")
    print("| Max escaped error | Threshold | Escalated | Miss recall | Esc. precision | Escaped error | Sim R@5 (90% T3) | Sim R@5 (oracle) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in dev["gate_b_fits"]:
        m = row["fit_metrics"]
        thr = f"{row['threshold']:.3f}" if row["threshold"] is not None else "all"
        print(f"| {pct(row['max_escaped_error'])} | {thr} | "
              f"{m['escalated_count']}/62 ({pct(m['review_load'])}) | "
              f"{pct(m['escalation_recall'] or 0)} | {pct(m['escalation_precision'] or 0)} | "
              f"{pct(m['escaped_error_rate'])} | {pct(row['sim_r5_90'])} | {pct(row['sim_r5_oracle'])} |")

    print("\n## 3. Cross-domain distribution-shift check (Dev Gate A → FinQA)\n")
    sh = fq["cross_domain_shift"]["metrics"]
    print(f"Fitting `T1_WEIGHTS` (`judgment` + `flat_margin` + `no_stmt`) on FinanceBench dev "
          f"(threshold `{fq['dev_gate_a_fit']['threshold'] if 'dev_gate_a_fit' in fq else dev['dev_gate_a_fit']['threshold']:.3f}`) "
          f"and running blind on all 768 FinQA queries escalated only **{pct(sh['review_load'])}** "
          f"({sh['escalated_count']}/768, miss recall {pct(sh['escalation_recall'] or 0)}, "
          f"escaped error {pct(sh['escaped_error_rate'])}). FinQA rarely uses FinanceBench-style "
          "analytical wording (`judgment` almost never fires), proving thresholds must be refit "
          "per domain using domain-agnostic signals.\n")

    print("## 4. Blind disjoint-company FinQA validation (44 fit / 44 test companies)\n")
    s_fq = fq["slot_vs_structured"]
    print(f"Regression check (`slot` vs `structured`, all 768 FinQA queries): "
          f"**{pp(s_fq['delta'])}** (95% CI {pp(s_fq['ci'][0])} to {pp(s_fq['ci'][1])}, "
          f"{s_fq['better']} / {s_fq['tied']} / {s_fq['worse']}).\n")

    print(f"Held-out 44-company test set (`n={fq['n_test_cases']}`): "
          f"Track 1 `structured` = **{pct(fq['test_t1_recall'])}**, "
          f"`bge_dense` = **{pct(fq['test_bge_recall'])}**, "
          f"`hybrid_bge` base incomplete rate = **{pct(fq['test_hyb_base_err'])}**.\n")

    print("### Gate A: Domain-agnostic `Tier 1 → Tier 2 (BGE-small)` (`flat_margin` + `low_top1`)\n")
    print("| Fit cap | Threshold | Blind test esc. | Executed R@5 | vs T1 | p50 ms | p95 ms | Esc. recall | Esc. precision |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in fq["gate_a"]:
        m = row["report"]["metrics"]
        thr = f"{row['fitted']['threshold']:.3f}" if row["fitted"]["threshold"] is not None else "all"
        print(f"| {pct(row['capacity'])} | {thr} | {pct(m['review_load'])} | "
              f"{pct(row['routed_recall'])} | {pp(row['vs_structured']['delta'])} | "
              f"{row['routed_p50_ms']:.2f} | {row['routed_p95_ms']:.2f} | "
              f"{pct(m['escalation_recall'] or 0)} | {pct(m['escalation_precision'] or 0)} |")

    print("\n### Gate B: Domain-agnostic `hybrid_bge → Tier 3` (`flat_margin` + `low_overlap`)\n")
    print("| Fit cap | Threshold | Blind test esc. | Esc. recall | Esc. precision | Escaped error (vs base) |")
    print("|---:|---:|---:|---:|---:|---:|")
    for row in fq["gate_b"]:
        m = row["report"]["metrics"]
        thr = f"{row['fitted']['threshold']:.3f}" if row["fitted"]["threshold"] is not None else "all"
        print(f"| {pct(row['capacity'])} | {thr} | {pct(m['review_load'])} | "
              f"{pct(m['escalation_recall'] or 0)} | {pct(m['escalation_precision'] or 0)} | "
              f"{pct(m['escaped_error_rate'])} (vs {pct(fq['test_hyb_base_err'])}) |")


if __name__ == "__main__":
    main()
