"""Generate TRACK4_RESULTS.md from committed Track 4 evaluation archives."""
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


def summarize(rows, getter, ms_getter=None):
    arms = [getter(r) for r in rows]
    out = {
        "n": len(arms),
        "r5": 100 * mean(a["outcome"] for a in arms),
        "c5": 100 * mean(a["complete"] for a in arms),
        "cn": sum(a["complete"] for a in arms),
        "mrr": mean(a["rr"] for a in arms),
        "ndcg": mean(a["ndcg"] for a in arms),
        "packed": sum(a.get("packed_complete", 0) for a in arms),
    }
    if ms_getter is not None:
        times = [ms_getter(r) for r in rows]
        out["p50"] = median(times)
        out["p95"] = p95(times)
    return out


def bootstrap_ci(rows, base_get, cand_get):
    base_map = {r["case_id"]: dict(group_id=r["group_id"], outcome=base_get(r)["outcome"]) for r in rows}
    cand_map = {r["case_id"]: dict(group_id=r["group_id"], outcome=cand_get(r)["outcome"]) for r in rows}
    res = paired_bootstrap(base_map, cand_map, n_bootstrap=10000, seed=42)
    lo, hi = res["ci"]
    better = sum(cand_map[c]["outcome"] > base_map[c]["outcome"] for c in base_map)
    tied = sum(cand_map[c]["outcome"] == base_map[c]["outcome"] for c in base_map)
    worse = sum(cand_map[c]["outcome"] < base_map[c]["outcome"] for c in base_map)
    return f"{100*res['delta']:+.2f} pp ({100*lo:+.2f} to {100*hi:+.2f} pp; {better}/{tied}/{worse})"


def fmt_ms(ms):
    return f"{ms/1000:.2f} s" if ms >= 1000 else f"{ms:.2f} ms"


def arm_line(label, stats, vs=None):
    latency = f"{fmt_ms(stats['p50'])} / {fmt_ms(stats['p95'])}" if "p95" in stats else "—"
    vs_txt = vs if vs is not None else "—"
    return (
        f"| {label} | {stats['r5']:.2f}% | {stats['cn']}/{stats['n']} | {stats['mrr']:.3f} | "
        f"{stats['ndcg']:.3f} | {stats['packed']}/{stats['n']} | {latency} | {vs_txt} |"
    )


def main():
    rows = read_lines("results/track4_dev.jsonl")
    misses = [r for r in rows if r["arms"]["B0"]["complete"] < 1]
    print("# Track 4 Results: Lazy Docling Packing and PageIndex/GraphRAG Fusion\n")
    print(
        "Measured on FinanceBench `dev` (`n=62`) against frozen baseline `B0` "
        "(`PyMuPDF` + `slot`). FinanceBench `selection` and `test` remain strictly sealed.\n"
    )

    print("## 1. All 62 FinanceBench Dev Queries\n")
    print("| Arm | Recall@5 | Complete@5 | MRR@5 | nDCG@5 | Packed Complete | Query p50 / p95 | vs `B0` (95% CI; B/T/W) |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    arms = [
        ("`B0` (`PyMuPDF` + `slot`)", "B0"),
        ("`G_note` (`slot` + `Note N` hops)", "G_note"),
        ("`G_tree` (`G_note` + PageIndex RRF `0.20`)", "G_tree"),
    ]
    if all("G_hybrid" in r["arms"] for r in rows):
        arms.append(("`G_hybrid` (`G_tree` + `bge-small` FAISS)", "G_hybrid"))
    base = summarize(rows, lambda r: r["arms"]["B0"], lambda r: r["arms"]["B0"]["ms"])
    print(arm_line(arms[0][0], base, "baseline"))
    for label, key in arms[1:]:
        stats = summarize(rows, lambda r, k=key: r["arms"][k], lambda r, k=key: r["arms"][k]["ms"])
        vs = bootstrap_ci(rows, lambda r: r["arms"]["B0"], lambda r, k=key: r["arms"][k])
        print(arm_line(label, stats, vs))
    print()

    print("## 2. Baseline Miss Slice (`n=10`)\n")
    print("| Arm | Recall@5 | Complete@5 | Recovered cases |")
    print("|---|---:|---:|---|")
    for label, key in arms:
        stats = summarize(misses, lambda r, k=key: r["arms"][k])
        recovered = [
            r["case_id"].replace("financebench_id_", "")
            for r in misses
            if r["arms"][key]["complete"] == 1
        ]
        rec = ", ".join(f"`{x}`" for x in recovered) if recovered else "none"
        print(f"| {label} | {stats['r5']:.2f}% | {stats['cn']}/{stats['n']} | {rec} |")
    print()

    print("## 3. Per-Case Flips Versus `B0`\n")
    print("| Arm | Better | Worse |")
    print("|---|---|---|")
    for _, key in arms[1:]:
        better = [r["case_id"].replace("financebench_id_", "") for r in rows if r["arms"][key]["outcome"] > r["arms"]["B0"]["outcome"]]
        worse = [r["case_id"].replace("financebench_id_", "") for r in rows if r["arms"][key]["outcome"] < r["arms"]["B0"]["outcome"]]
        print(
            f"| `{key}` | {', '.join(f'`{x}`' for x in better) or 'none'} | "
            f"{', '.join(f'`{x}`' for x in worse) or 'none'} |"
        )
    print()

    pack_path = Path("results/track4_pack.jsonl")
    if pack_path.exists():
        pack_rows = read_lines(pack_path)
        print("## 4. Lazy Docling Packing On The Cached Two-Filing Slice\n")
        print(
            "Search page IDs stay frozen. Docling text is overlaid only onto the already-ranked "
            f"pages of `{pack_rows[0]['doc']}` and related cached filings (`n={len(pack_rows)}`).\n"
        )
        print("| Arm | Recall@5 | Packed Complete | Median packed tokens |")
        print("|---|---:|---:|---:|")
        for label, key in [
            ("`B0` PyMuPDF packing", "B0"),
            ("`G_note` PyMuPDF packing", "G_note"),
            ("`L_docling_B0` lazy Docling overlay on `B0` pages", "L_docling_B0"),
            ("`L_docling_G_note` lazy Docling overlay on `G_note` pages", "L_docling_G_note"),
        ]:
            stats = summarize(pack_rows, lambda r, k=key: r["arms"][k])
            tokens = median(r["arms"][key]["packed_tokens"] for r in pack_rows)
            print(f"| {label} | {stats['r5']:.2f}% | {stats['packed']}/{stats['n']} | {tokens:.0f} |")
        print()

    lazy_path = Path("results/track4_lazy_docling.json")
    if lazy_path.exists():
        lazy = json.loads(lazy_path.read_text())
        print("## 5. Timed Lazy Docling Subset Parse\n")
        print(
            f"Live Docling on `{lazy['doc']}` ranked pages `{lazy['pages']}` "
            f"({lazy['lazy_pages']} of {lazy['full_filing_pages']} filing pages) took "
            f"**{lazy['elapsed_s']:.1f} s** ({lazy['sec_per_page']:.2f} s/page). "
            f"Unselected pages unchanged: `{lazy['unselected_unchanged']}`.\n"
        )

    print("## 6. Verdict\n")
    note = summarize(rows, lambda r: r["arms"]["G_note"])
    tree = summarize(rows, lambda r: r["arms"]["G_tree"])
    base_c = summarize(rows, lambda r: r["arms"]["B0"])
    note_worse = [r["case_id"] for r in rows if r["arms"]["G_note"]["outcome"] < r["arms"]["B0"]["outcome"]]
    tree_worse = [r["case_id"] for r in rows if r["arms"]["G_tree"]["outcome"] < r["arms"]["B0"]["outcome"]]
    if note["cn"] >= base_c["cn"] and note["r5"] >= base_c["r5"] and not note_worse:
        print(
            f"- Keep `G_note` as the financial candidate: Recall@5 {note['r5']:.2f}% "
            f"and Complete@5 {note['cn']}/{note['n']} versus `B0` {base_c['r5']:.2f}% "
            f"and {base_c['cn']}/{base_c['n']}, with no Recall@5 regressions. "
            f"The paired CI still includes 0, so `selection` stays sealed."
        )
    else:
        print(
            f"- Do not promote `G_note`: Recall@5 {note['r5']:.2f}% / Complete@5 "
            f"{note['cn']}/{note['n']} versus `B0` {base_c['r5']:.2f}% / {base_c['cn']}/{base_c['n']}."
        )
    print(
        f"- Keep `G_tree` experimental: Recall@5 {tree['r5']:.2f}%, Complete@5 {tree['cn']}/{tree['n']}, "
        f"MRR {tree['mrr']:.3f} versus `B0` {base_c['mrr']:.3f}; regressions: "
        f"{', '.join(tree_worse) if tree_worse else 'none'}."
    )
    if all("G_hybrid" in r["arms"] for r in rows):
        hyb = summarize(rows, lambda r: r["arms"]["G_hybrid"])
        hyb_worse = [r["case_id"] for r in rows if r["arms"]["G_hybrid"]["outcome"] < r["arms"]["B0"]["outcome"]]
        print(
            f"- Keep `G_hybrid` experimental: Recall@5 {hyb['r5']:.2f}%, Complete@5 {hyb['cn']}/{hyb['n']}; "
            f"regressions: {', '.join(hyb_worse) if hyb_worse else 'none'}."
        )
    print("- `--arm bm25 --policy raw` remains the general default.")
    print("- Lazy Docling is available for packing the already-ranked pages; it does not change search IDs.")
    print("- FinanceBench `selection` and `test` stay sealed unless a later selection-split comparison is opened.")


if __name__ == "__main__":
    main()
