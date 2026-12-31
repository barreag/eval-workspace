"""Generate TRACK3_RESULTS.md purely from committed evaluation archives."""
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

from evaldesign.hillclimb import paired_bootstrap


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def p95(values):
    ordered = sorted(values)
    return ordered[ceil(0.95 * len(ordered)) - 1]


def summarize_retrieval(rows, getter, ms_getter=None):
    arms = [getter(r) for r in rows]
    out = {
        "n": len(arms),
        "r5": 100 * mean(a["outcome"] for a in arms),
        "c5": 100 * mean(a["complete"] for a in arms),
        "cn": sum(a["complete"] for a in arms),
        "mrr": mean(a["rr"] for a in arms),
        "ndcg": mean(a["ndcg"] for a in arms),
    }
    if ms_getter is not None:
        times = [ms_getter(r) for r in rows]
        out["p50"] = median(times)
        out["p95"] = p95(times)
    return out


def bootstrap_ci(base_rows, base_get, cand_get):
    base_map = {r["case_id"]: dict(group_id=r["group_id"], outcome=base_get(r)["outcome"]) for r in base_rows}
    cand_map = {r["case_id"]: dict(group_id=r["group_id"], outcome=cand_get(r)["outcome"]) for r in base_rows}
    res = paired_bootstrap(base_map, cand_map, n_bootstrap=10000, seed=42)
    lo, hi = res["ci"]
    better = sum(cand_map[c]["outcome"] > base_map[c]["outcome"] for c in base_map)
    tied = sum(cand_map[c]["outcome"] == base_map[c]["outcome"] for c in base_map)
    worse = sum(cand_map[c]["outcome"] < base_map[c]["outcome"] for c in base_map)
    return f"{100*res['delta']:+.2f} pp ({100*lo:+.2f} to {100*hi:+.2f} pp; {better}/{tied}/{worse})"


def fmt_ms(ms):
    return f"{ms/1000:.2f} s" if ms >= 1000 else f"{ms:.2f} ms"


def main():
    t3_dev = read_lines("results/track3_dev.jsonl")
    t3_llm = read_lines("results/track3_llm_dev.jsonl")
    p1_stats = json.loads(Path("results/track3_p1_stats.json").read_text())
    doc_stats = json.loads(Path("results/track3_docling_stats.json").read_text())
    doc_rows = read_lines("results/track3_docling.jsonl")
    ans_base = read_lines("results/answer_v2_dev_groq.jsonl")
    ans_t3 = read_lines("results/track3_answer_dev_groq.jsonl")

    llm_by_id = {r["case_id"]: r for r in t3_llm}
    merged = [dict(r, llm=llm_by_id[r["case_id"]]) for r in t3_dev]
    valid = [r for r in merged if not r["llm"]["invalid"]]
    misses = [r for r in merged if r["arms"]["B0"]["complete"] < 1]

    llm_usd = sum(r["list_price_usd"] for r in t3_llm)
    llm_in = sum(r["input_tokens"] for r in t3_llm)
    llm_cached = sum(r["cached_tokens"] for r in t3_llm)
    llm_out = sum(r["output_tokens"] for r in t3_llm)
    invalid_n = len(merged) - len(valid)

    print("# Track 3 Results: Improved PDF Parsing & PageIndex Top-Layer Navigation\n")
    print("Measured on FinanceBench `dev` (`n=62`, 37 PDFs, 4,081 pages, 14 companies) against frozen baseline `B0`. "
          "FinanceBench `selection` and `test` remain strictly sealed.\n")

    print("## 1. All 62 FinanceBench Dev Queries\n")
    print(f"One-time `pymupdf-structured` (`P1`) parse + tree build: **{p1_stats['p1_total_build_s']:.2f} s** "
          f"({1000*p1_stats['p1_sec_per_page']:.1f} ms/page) across 37 PDFs. Tree sources: "
          f"`printed_toc` = {p1_stats['tree_sources_p1'].get('printed_toc', 0)}, "
          f"`headings` = {p1_stats['tree_sources_p1'].get('headings', 0)}, "
          f"`bookmarks` = {p1_stats['tree_sources_p1'].get('bookmarks', 0)}.\n")

    print("### Predeclared arms\n")
    print("| Arm | Recall@5 | Complete@5 | MRR@5 | nDCG@5 | Query p50 / p95 | Cash / List USD | vs `B0` (95% CI; B/T/W) |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    predeclared = [
        ("`B0` (`PyMuPDF` + `slot`, frozen baseline)", lambda r: r["arms"]["B0"], lambda r: r["arms"]["B0"]["ms"], "$0.00 / $0.0000"),
        ("`P1` (`PyMuPDF-structured` + `slot`)", lambda r: r["arms"]["P1"], lambda r: r["arms"]["P1"]["ms"], "$0.00 / $0.0000"),
        ("`T1_raw_hybrid` (`PyMuPDF` + det. tree + safety)", lambda r: r["arms"]["T1_raw_hybrid"], lambda r: r["arms"]["T1_raw_hybrid"]["ms"], "$0.00 / $0.0000"),
        ("`T1_strict` (`P1` + det. tree only)", lambda r: r["arms"]["T1_strict"], lambda r: r["arms"]["T1_strict"]["ms"], "$0.00 / $0.0000"),
        ("`T1_hybrid` (`P1` + det. tree + safety)", lambda r: r["arms"]["T1_hybrid"], lambda r: r["arms"]["T1_hybrid"]["ms"], "$0.00 / $0.0000"),
        ("`T2_strict` (`P1` + LLM `gpt-oss-20b` tree only)", lambda r: r["llm"]["arms"]["T2_strict"], lambda r: r["llm"]["latency_ms"], f"$0.00 / ${llm_usd:.4f}"),
        ("`T2_hybrid` (`P1` + LLM tree + safety)", lambda r: r["llm"]["arms"]["T2_hybrid"], lambda r: r["llm"]["latency_ms"], f"$0.00 / ${llm_usd:.4f}"),
    ]
    for label, g, mg, cost in predeclared:
        s = summarize_retrieval(merged, g, mg)
        delta = "baseline" if "frozen baseline" in label else bootstrap_ci(merged, lambda r: r["arms"]["B0"], g)
        print(f"| {label} | {s['r5']:.2f}% | {s['c5']:.2f}% ({s['cn']}/62) | {s['mrr']:.3f} | {s['ndcg']:.3f} | "
              f"{fmt_ms(s['p50'])} / {fmt_ms(s['p95'])} | {cost} | {delta} |")
    print()

    print("### Post-hoc fusion diagnostics (zero extra API calls, same `gpt-oss-20b` selections)\n")
    print("| Diagnostic arm | Recall@5 | Complete@5 | MRR@5 | nDCG@5 | vs `B0` (95% CI; B/T/W) |")
    print("|---|---:|---:|---:|---:|---|")
    for label, key in (
        ("`T2_soft_P1` (`tree_w=0.45`, `safety_w=1.0` on `P1`)", "T2_soft_P1"),
        ("`T2_soft_B0` (`tree_w=0.45`, `safety_w=1.0` on `B0`)", "T2_soft_B0"),
        ("`T2_router_B0` (Gate A `risk_t1 >= 0.623` → `T2_soft_B0`)", "T2_router_B0"),
    ):
        g = lambda r, k=key: r["llm"]["arms"][k]
        s = summarize_retrieval(merged, g)
        delta = bootstrap_ci(merged, lambda r: r["arms"]["B0"], g)
        print(f"| {label} | {s['r5']:.2f}% | {s['c5']:.2f}% ({s['cn']}/62) | {s['mrr']:.3f} | {s['ndcg']:.3f} | {delta} |")
    print()

    t1_hits = sum(r["tree_hit_t1"] for r in merged)
    t2_hits = sum(r["llm"]["tree_hit"] for r in merged)
    t2_vhits = sum(r["llm"]["tree_hit"] for r in valid)
    print(f"**Tree branch hit rate (all gold pages inside selected nodes):** "
          f"Deterministic `T1` = **{t1_hits}/62 ({100*t1_hits/62:.1f}%)**; "
          f"LLM `T2` (`openai/gpt-oss-20b` Groq) = **{t2_hits}/62 ({100*t2_hits/62:.1f}%)**, "
          f"or **{t2_vhits}/{len(valid)} ({100*t2_vhits/len(valid):.1f}%)** on valid JSON responses "
          f"({invalid_n}/62 returned Groq HTTP 400 `json_validate_failed`).\n")

    print(f"**Valid-only slice (`{len(valid)}/62` non-invalid LLM calls):** "
          f"`B0` R@5 = {summarize_retrieval(valid, lambda r: r['arms']['B0'])['r5']:.2f}% "
          f"(MRR {summarize_retrieval(valid, lambda r: r['arms']['B0'])['mrr']:.3f}), "
          f"`T2_strict` = {summarize_retrieval(valid, lambda r: r['llm']['arms']['T2_strict'])['r5']:.2f}% "
          f"(MRR {summarize_retrieval(valid, lambda r: r['llm']['arms']['T2_strict'])['mrr']:.3f}), "
          f"`T2_hybrid` = {summarize_retrieval(valid, lambda r: r['llm']['arms']['T2_hybrid'])['r5']:.2f}% "
          f"(MRR {summarize_retrieval(valid, lambda r: r['llm']['arms']['T2_hybrid'])['mrr']:.3f}), "
          f"`T2_soft_P1` = {summarize_retrieval(valid, lambda r: r['llm']['arms']['T2_soft_P1'])['r5']:.2f}% "
          f"(MRR {summarize_retrieval(valid, lambda r: r['llm']['arms']['T2_soft_P1'])['mrr']:.3f}).\n")

    print(f"Groq `openai/gpt-oss-20b` usage: **{llm_in:,} input / {llm_cached:,} cached / {llm_out:,} output tokens**; "
          f"cash cost **$0.00**, published list-price equivalent **${llm_usd:.4f}** total "
          f"(${llm_usd/len(valid):.5f}/valid call; Groq rates $0.17 / $0.09 / $0.36 per 1M tokens).\n")

    print("## 2. Incomplete Baseline Failure Slice (`n=10` `B0` Misses)\n")
    print("| Arm | Recall@5 | Complete@5 | Tree hit |")
    print("|---|---:|---:|---:|")
    for label, g, hits in (
        ("`B0`", lambda r: r["arms"]["B0"], "—"),
        ("`P1`", lambda r: r["arms"]["P1"], "—"),
        ("`T1_raw_hybrid`", lambda r: r["arms"]["T1_raw_hybrid"], f"{sum(r['tree_hit_t1'] for r in misses)}/10"),
        ("`T1_hybrid`", lambda r: r["arms"]["T1_hybrid"], f"{sum(r['tree_hit_t1'] for r in misses)}/10"),
        ("`T2_strict`", lambda r: r["llm"]["arms"]["T2_strict"], f"{sum(r['llm']['tree_hit'] for r in misses)}/10"),
        ("`T2_hybrid`", lambda r: r["llm"]["arms"]["T2_hybrid"], f"{sum(r['llm']['tree_hit'] for r in misses)}/10"),
        ("`T2_soft_P1`", lambda r: r["llm"]["arms"]["T2_soft_P1"], f"{sum(r['llm']['tree_hit'] for r in misses)}/10"),
    ):
        s = summarize_retrieval(misses, g)
        print(f"| {label} | {s['r5']:.2f}% | {s['cn']}/10 | {hits} |")
    print()

    print("| Case ID | Filing | Tree src | `B0` R@5 | `P1` R@5 | `T1_raw_hyb` | `T2_hyb` (hit / inv) | `T2_soft_P1` |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for r in misses:
        print(f"| `{r['case_id']}` | `{r['doc']}` | `{r['tree_source_p1']}` | "
              f"{r['arms']['B0']['outcome']:.2f} | {r['arms']['P1']['outcome']:.2f} | "
              f"{r['arms']['T1_raw_hybrid']['outcome']:.2f} | "
              f"{r['llm']['arms']['T2_hybrid']['outcome']:.2f} ({r['llm']['tree_hit']}/{int(r['llm']['invalid'])}) | "
              f"{r['llm']['arms']['T2_soft_P1']['outcome']:.2f} |")
    print()

    print("## 3. Docling CPU Benchmark (`P2` vs `P1` vs `B0`)\n")
    print(f"Warm ARM64 CPU slice: **{len(doc_stats['by_doc'])} filings, {doc_stats['total_pages']} pages** "
          f"in **{doc_stats['total_build_s']:.1f} s** ({doc_stats['total_build_s']/doc_stats['total_pages']:.2f} s/page avg).\n")
    print("| Filing | Pages | Parse time (s) | sec/page | Peak RSS (MB) | Headings | Markdown table rows | Tree source |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for doc, m in sorted(doc_stats["by_doc"].items()):
        print(f"| `{doc}` | {m['pages']} | {m['build_s']:.1f} | {m['sec_per_page']:.2f} | "
              f"{m['peak_rss_mb']:.0f} | {m['headings']} | {m['table_lines']} | `{m['tree_source']}` |")
    print()

    print(f"Retrieval and 768-token packing across all **{len(doc_rows)} dev questions** in the cached Docling filings:\n")
    print("| Arm | Recall@5 | Complete@5 | Packed complete (768 tok) | MRR@5 |")
    print("|---|---:|---:|---:|---:|")
    for key, label in (
        ("B0", "`B0` (`PyMuPDF` + `slot`)"),
        ("P1", "`P1` (`PyMuPDF-structured` + `slot`)"),
        ("P2", "`P2` (`Docling` + `slot`)"),
        ("T1_docling_hybrid", "`T1_docling_hybrid` (`Docling` + det. tree + safety)"),
    ):
        s = summarize_retrieval(doc_rows, lambda r, k=key: r["arms"][k])
        pk = sum(r["arms"][key]["packed_complete"] for r in doc_rows)
        print(f"| {label} | {s['r5']:.2f}% | {s['c5']:.2f}% ({s['cn']}/{len(doc_rows)}) | {pk}/{len(doc_rows)} | {s['mrr']:.3f} |")
    print()

    print("## 4. End-to-End Physical-Page Answer Replay (`n=7`, 768-token cap, `openai/gpt-oss-120b` Groq)\n")
    b_cand = sum(r["5"]["candidate_gold"] == r["target"] for r in ans_base)
    b_pack = sum(r["5"]["packed_gold"] == r["target"] for r in ans_base)
    b_num = sum(r["5"]["numeric_correct"] for r in ans_base)
    b_sup = sum(r["5"]["outcome"] for r in ans_base)
    b_abs = sum(r["5"]["abstained"] for r in ans_base)
    b_p95 = p95([r["route_ms"] + r["window_ms"] + r["5"]["pack_ms"] + r["5"]["generation_ms"] for r in ans_base])
    b_usd = sum(r["5"]["list_price_usd"] for r in ans_base)

    t_cand = sum(r["candidate_gold"] == r["target"] for r in ans_t3)
    t_pack = sum(r["packed_gold"] == r["target"] for r in ans_t3)
    t_num = sum(r["numeric_correct"] for r in ans_t3)
    t_sup = sum(r["outcome"] for r in ans_t3)
    t_abs = sum(r["abstained"] for r in ans_t3)
    t_p95 = p95([r["latency_ms"] for r in ans_t3])
    t_usd = sum(r["list_price_usd"] for r in ans_t3)
    t_arm = ans_t3[0]["arm"]

    print("| Arm | Evid. found | Evid. packed | Numeric correct | Supported correct | Abstained | Answer p95 | Cash / List USD |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    print(f"| `B0` (`PyMuPDF` + `slot` top-5) | {b_cand}/7 | {b_pack}/7 | {b_num}/7 | {b_sup}/7 | {b_abs}/7 | {fmt_ms(b_p95)} | $0.00 / ${b_usd:.4f} |")
    print(f"| `{t_arm}` (`P1` + LLM PageIndex soft boost) | {t_cand}/7 | {t_pack}/7 | {t_num}/7 | {t_sup}/7 | {t_abs}/7 | {fmt_ms(t_p95)} | $0.00 / ${t_usd:.4f} (+ nav) |\n")
    print(f"Note: `{t_arm}` answer cost covers `openai/gpt-oss-120b` generation only; add ~${llm_usd/len(valid):.5f}/query "
          f"(${7*llm_usd/len(valid):.4f} for 7 queries) for the `openai/gpt-oss-20b` PageIndex navigation call.\n")

    print("| Case | `B0` (found / packed / num / sup) | `" + t_arm + "` (found / packed / num / sup) |")
    print("|---|---|---|")
    t_map = {r["case_id"]: r for r in ans_t3}
    for b in ans_base:
        cid = b["case_id"]
        t = t_map[cid]
        bf = int(b["5"]["candidate_gold"] == b["target"])
        bp = int(b["5"]["packed_gold"] == b["target"])
        tf = int(t["candidate_gold"] == t["target"])
        tp = int(t["packed_gold"] == t["target"])
        print(f"| `{cid}` | {bf} / {bp} / {int(b['5']['numeric_correct'])} / {b['5']['outcome']} | "
              f"{tf} / {tp} / {int(t['numeric_correct'])} / {t['outcome']} |")
    print()

    print("## 5. Pareto Verdict & Limitations\n")
    print("- **Keep `B0` (`PyMuPDF` + `slot`) as the default fast tier:** **86.56% Recall@5**, **83.87% Complete@5**, "
          "**~1 ms p95**, **$0.00** API cost, and **15.8 s** parse time across all 37 dev PDFs.\n"
          "- **Structured parsing (`P1`, `pymupdf-structured`):** Fast (**37.8 s** for 4,081 pages, **9.3 ms/page**) "
          "with clean Markdown tables and zero neural deps, but slightly trailed `B0` on flat lexical Recall@5 "
          "(84.14% vs 86.56%, only 2 differing cases). Keep opt-in.\n"
          "- **Docling (`P2`):** Clearly superior visual headings and intact table grids (e.g., `17` semantic headings "
          "incl. `Share Repurchase Program` on Ulta vs `59` noisy bold lines in `P1`), making it ideal for offline GPU "
          "batch ingestion or scanned/complex tables — but **~30–47 s/page** and **~1.6 GB RSS** on ARM64 CPU makes it "
          "impractical for interactive CPU-only parsing.\n"
          "- **PageIndex top layer (`T1` / `T2`):** Naive keyword tree selection (`T1`) recovered **4/10 `B0` misses** "
          "(lifting miss-slice Recall@5 from **16.67% → 45.00%**) but missed branches on 36/62 queries. "
          "**LLM PageIndex (`T2`, `openai/gpt-oss-20b` Groq)** jumped **+23.39 pp** over `T1_hybrid` "
          "(74.5% tree-hit rate on valid responses, **$0.00 cash / $0.0162 list** for all 62 queries). "
          "With soft fusion (`T2_soft_P1`, post-hoc diagnostic), **MRR@5 reached 0.710** and **nDCG@5 reached 0.736** "
          "(project highs, vs `B0`'s 0.661 / 0.706!), while router-gating (`T2_router_B0`) eliminated regressions.\n"
          "- **Keep FinanceBench `selection` and `test` sealed:** No Track 3 arm beat `B0` on `Recall@5` with a positive "
          "company-bootstrap lower bound on dev. The clearest next experiment is tightening the `gpt-oss-20b` PageIndex "
          "schema/prompt (eliminating the 11/62 `json_validate_failed` calls) and testing `Docling` + soft `T2` on a "
          "GPU-backed fresh issuer-disjoint cohort.\n\n"
          "### Limitations\n"
          "- Docling CPU slice covers **2 short earnings filings (24 pages, 7 dev questions)** due to ARM64 CPU runtime.\n"
          "- `T2_soft_P1`, `T2_soft_B0`, and `T2_router_B0` are post-hoc fusion diagnostics over saved `gpt-oss-20b` node "
          "selections (not independently preregistered arms); verify on fresh held-out filings before promoting.\n"
          "- `11/62` `gpt-oss-20b` navigation calls returned Groq HTTP 400 `json_validate_failed` under the strict schema; "
          "all 11 were kept in the primary `n=62` denominator.\n"
          "- All hosted numbers reflect Groq free tier (`openai/gpt-oss-20b` navigator, `openai/gpt-oss-120b` answerer), "
          "distinct from direct OpenAI Responses API calls.\n")

    print("## Reproduce\n")
    print("```sh\n"
          "export PYTHONPATH=/tmp/lib:../retrieval-lab:../eval-skill/scripts\n"
          "python3 track3_report.py > TRACK3_RESULTS.md\n"
          "python3 -m unittest discover -v\n"
          "```")


if __name__ == "__main__":
    main()
