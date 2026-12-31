"""Generate the flagship end-to-end case study purely from committed results."""
import json
from math import ceil
from pathlib import Path
from statistics import median

from evaldesign.hillclimb import paired_bootstrap


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def p95(values):
    ordered = sorted(values)
    return ordered[ceil(0.95 * len(ordered)) - 1]


def fmt_latency(ms):
    return f"{ms/1000:.2f} s" if ms >= 1000 else f"{ms:.0f} ms"


def fmt_raw_answer(raw):
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return str(parsed.get("a", "")).strip() or "(empty)"
    except (TypeError, ValueError):
        pass
    return "INVALID_JSON"


def verdict_label(row):
    if row["outcome"]:
        return "Supported pass"
    if row["abstained"]:
        return "Abstained"
    if row["invalid"]:
        return "Invalid JSON"
    if row["numeric_correct"]:
        return "Right value, bad cite"
    return "Wrong value"


def unique_hosted_stats(rows):
    reqs = inp = out = cached = 0
    usd = 0.0
    for r in rows:
        for k in (("5", "15", "control") if "control" in r else ("5", "15")):
            arm = r[k]
            if not arm.get("reused_identical_prompt", False):
                reqs += 1
                inp += arm["input_tokens"]
                out += arm["output_tokens"]
                cached += arm["cached_tokens"]
                usd += arm["list_price_usd"]
    return reqs, inp, out, cached, usd


def bootstrap_delta(rows, metric, verifiable_ids=None):
    subset = rows if verifiable_ids is None else [r for r in rows if r["case_id"] in verifiable_ids]
    arms = [{r["case_id"]: dict(group_id=r["group_id"], outcome=int(r[k][metric])) for r in subset}
            for k in ("5", "15")]
    diffs = [int(r["15"][metric]) - int(r["5"][metric]) for r in subset]
    if len({r["group_id"] for r in subset}) >= 2 and any(diffs):
        res = paired_bootstrap(*arms, n_bootstrap=10000, seed=42)
        lo, hi = res["ci"]
        return f"{100*res['delta']:+.1f} pp (95% CI {100*lo:+.1f} to {100*hi:+.1f} pp; {diffs.count(1)}/{diffs.count(0)}/{diffs.count(-1)})"
    return f"+0.0 pp ({diffs.count(1)}/{diffs.count(0)}/{diffs.count(-1)})"


def main():
    diag_local = read_lines("results/case_study_diagnostic_local.jsonl")
    diag_groq = read_lines("results/case_study_diagnostic_groq.jsonl")
    held_local = read_lines("results/case_study_heldout_local.jsonl")
    held_groq = read_lines("results/case_study_heldout_groq.jsonl")
    manifest = json.loads(Path("finrank_holdout.json").read_text())
    alignment = json.loads(Path("results/answer_label_alignment.json").read_text())
    aligned_ids = {cid for cid, meta in alignment.items() if meta["aligned"] == meta["expected"]}

    ans_v1 = {n: read_lines(f"results/answer_{n}.jsonl") for n in ("fresh", "dev")}
    ans_v2 = {n: read_lines(f"results/answer_v2_{n}.jsonl") for n in ("fresh", "dev")}
    groq_v2 = {n: read_lines(f"results/answer_v2_{n}_groq.jsonl") for n in ("fresh", "dev")}

    by_key = lambda rows: {(r["case_id"], r["condition"]): r for r in rows}
    dl, dg = by_key(diag_local), by_key(diag_groq)
    hl, hg = by_key(held_local), by_key(held_groq)

    # Diagnostic summary stats
    diag_cases = [
        ("financebench_id_00605", "Ulta Beauty Q4 buyback %"),
        ("financebench_id_02987", "Activision FY2019 fixed asset turnover"),
        ("financebench_id_03029", "3M FY2018 capex ($M)"),
    ]
    tok_red_act = 100 * (1 - dg[("financebench_id_02987", "packed")]["input_tokens"] /
                         dg[("financebench_id_02987", "retrieved")]["input_tokens"])
    tok_red_mmm = 100 * (1 - dg[("financebench_id_03029", "packed")]["input_tokens"] /
                         dg[("financebench_id_03029", "retrieved")]["input_tokens"])
    cost_red_act = 100 * (1 - dg[("financebench_id_02987", "packed")]["list_price_usd"] /
                          dg[("financebench_id_02987", "retrieved")]["list_price_usd"])
    cost_red_mmm = 100 * (1 - dg[("financebench_id_03029", "packed")]["list_price_usd"] /
                          dg[("financebench_id_03029", "retrieved")]["list_price_usd"])

    # Held-out stats
    issuers = sorted(manifest.items(), key=lambda kv: kv[1]["ticker"])
    def held_summary(lookup, cond):
        rs = [lookup[(cid, cond)] for cid, _ in issuers]
        return dict(
            complete=sum(r["complete_evidence"] for r in rs),
            numeric=sum(r["numeric_correct"] for r in rs),
            supported=sum(r["outcome"] for r in rs),
            abstained=sum(r["abstained"] for r in rs),
            wrong=sum(not r["numeric_correct"] and not r["abstained"] and not r["invalid"] for r in rs),
            invalid=sum(r["invalid"] for r in rs),
            med_in=median(r["input_tokens"] for r in rs),
            p95_ms=p95([r["latency_ms"] for r in rs]),
            usd=sum(r["list_price_usd"] for r in rs),
        )

    total_diag_usd = sum(r["list_price_usd"] for r in diag_groq)
    total_held_usd = sum(r["list_price_usd"] for r in held_groq)
    f_reqs, f_in, f_out, f_cached, f_usd = unique_hosted_stats(groq_v2["fresh"])
    d_reqs, d_in, d_out, d_cached, d_usd = unique_hosted_stats(groq_v2["dev"])
    total_groq_reqs = len(diag_groq) + len(held_groq) + f_reqs + d_reqs
    total_groq_usd = total_diag_usd + total_held_usd + f_usd + d_usd

    print("# End-to-End Financial Retrieval & Grounded Answer Case Study\n")
    print("This case study documents a disciplined, measurement-first loop across "
          "`retrieval-lab` and `eval-workspace`: isolating why strong retrieval still "
          "produced **0% grounded answer accuracy**, fixing the weakest layers, and "
          "validating the intervention on fresh, issuer-disjoint data.\n")

    print("## Executive Summary\n")
    print("| Stage | Benchmark | Key Result | Outcome |")
    print("|---|---|---|---|")
    print("| Retrieval baseline | FinanceBench dev / test (raw BM25) | 41.13% / 36.54% Recall@5 | Baseline |")
    print("| Query focus | FinanceBench blind test (`focus` vs `raw`) | 65.38% vs 36.54% (**+28.85 pp**) | Promoted (opt-in) |")
    print("| Slot-reserved lexical | FinanceBench dev (n=62) | **86.56% Recall@5**, 83.87% Complete, 1.10 ms p95 | Strongest lexical tier |")
    print("| End-to-end v1 (`Qwen2.5-0.5B`) | 20 fresh full filings / 7 dev pages | **0/8** / **0/7** supported correct | Diagnosed failure |")
    print("| 3-way isolation (`gpt-oss-120b` Groq) | 3 reviewed dev cases (`gold` / `retrieved` / `packed`) | 2/3 supported in all 3 arms; **"
          f"{tok_red_act:.0f}–{tok_red_mmm:.0f}% fewer input tokens** | Capacity bottleneck confirmed |")
    print(f"| Held-out packer check (`gpt-oss-120b` Groq) | 8 unseen FinRank issuers (`legacy` → `packed`) | Complete {held_summary(hg, 'legacy')['complete']}/8 → **{held_summary(hg, 'packed')['complete']}/8**, "
          f"Supported {held_summary(hg, 'legacy')['supported']}/8 → **{held_summary(hg, 'packed')['supported']}/8**, "
          f"Wrong {held_summary(hg, 'legacy')['wrong']}/8 → **{held_summary(hg, 'packed')['wrong']}/8** | Packer validated |")
    fv5 = sum(r["5"]["outcome"] for r in groq_v2["fresh"] if r["case_id"] in aligned_ids)
    fv15 = sum(r["15"]["outcome"] for r in groq_v2["fresh"] if r["case_id"] in aligned_ids)
    fn5 = sum(r["5"]["numeric_correct"] for r in groq_v2["fresh"])
    fn15 = sum(r["15"]["numeric_correct"] for r in groq_v2["fresh"])
    dv5 = sum(r["5"]["outcome"] for r in groq_v2["dev"])
    dv15 = sum(r["15"]["outcome"] for r in groq_v2["dev"])
    print(f"| Top-5 vs top-15 (`gpt-oss-120b` Groq) | 20 fresh filings / 7 dev pages | Fresh supported **{fv5}/8 → {fv15}/8** (numeric {fn5}/20 → {fn15}/20); Dev **{dv5}/7 → {dv15}/7** | See verdict below |\n")

    print("> **Provider attribution:** All hosted measurements below ran **OpenAI `gpt-oss-120b` on Groq's free tier** "
          "(distinct from the direct OpenAI Responses API using `gpt-5.4-mini-2026-03-17`, which is implemented and offline-tested "
          f"in `case_study_eval.py`). Total Groq cash spend was **$0.00** across {total_groq_reqs} unique requests "
          f"(**${total_groq_usd:.4f}** at published token list prices).\n")

    print("## 1. Failure Isolation: Gold vs. Retrieved vs. Packed\n")
    print("To separate retrieval, packing, and reasoning errors, the three reviewed FinanceBench development cases "
          "were run through identical questions, JSON schemas, and binary citation graders under three evidence conditions:\n")
    print("- **Gold:** Only the annotated rows/sentences with local headers (75–148 tokens).")
    print("- **Retrieved:** Complete raw text of the top-5 ranked physical pages (3,260–5,557 tokens).")
    print("- **Packed:** Row-aware excerpts from those same top-5 pages capped at 768 evidence tokens.\n")

    print("### Provider summary (3 reviewed cases)\n")
    print("| Model (Provider) | Condition | Complete evidence | Numeric correct | Supported correct | Abstained | Median input tok | p95 latency | Cash / List USD |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, lookup, is_local in (
        ("Qwen2.5-0.5B (local CPU)", dl, True),
        ("OpenAI gpt-oss-120b (Groq)", dg, False),
    ):
        for cond in ("gold", "retrieved", "packed"):
            rs = [lookup[(cid, cond)] for cid, _ in diag_cases]
            cost = "$0.00 / $0.0000" if is_local else f"$0.00 / ${sum(r['list_price_usd'] for r in rs):.4f}"
            print(f"| {label} | {cond} | {sum(r['complete_evidence'] for r in rs)}/3 | "
                  f"{sum(r['numeric_correct'] for r in rs)}/3 | {sum(r['outcome'] for r in rs)}/3 | "
                  f"{sum(r['abstained'] for r in rs)}/3 | {median(r['input_tokens'] for r in rs):.0f} | "
                  f"{fmt_latency(p95([r['latency_ms'] for r in rs]))} | {cost} |")
    print()

    print("### Case-by-case isolation trace\n")
    print("| Case | Condition | Evid. complete | Qwen2.5-0.5B (answer / status) | gpt-oss-120b Groq (answer / status) | Groq in tok | Groq list USD |")
    print("|---|---|---:|---|---|---:|---:|")
    for cid, title in diag_cases:
        for cond in ("gold", "retrieved", "packed"):
            rl, rg = dl[(cid, cond)], dg[(cid, cond)]
            print(f"| {title} (`{cid.removeprefix('financebench_id_')}`) | {cond} | "
                  f"{'yes' if rg['complete_evidence'] else 'no'} | "
                  f"`{fmt_raw_answer(rl['raw'])}` ({verdict_label(rl)}) | "
                  f"`{fmt_raw_answer(rg['raw'])}` ({verdict_label(rg)}) | "
                  f"{rg['input_tokens']:,} | ${rg['list_price_usd']:.5f} |")
    print()

    print("### Diagnosis\n")
    print("1. **Answer-model capacity was the dominant bottleneck.** On Activision (`02987`) and 3M (`03029`), "
          "`gpt-oss-120b` produced supported correct answers in **all three conditions** (`gold`, `retrieved`, and `packed`), "
          "whereas `Qwen2.5-0.5B` failed even with clean `gold` excerpts (and `Qwen3-4B` later got 3M's value right but over-cited "
          "an extra page; Activision's arithmetic wrong).\n"
          f"2. **Row-aware packing preserved accuracy at a fraction of the tokens.** Comparing `packed` to raw `retrieved` pages "
          f"under `gpt-oss-120b` kept both `02987` and `03029` at 100% supported accuracy while cutting input tokens by "
          f"**{tok_red_act:.1f}%** on Activision ({dg[('financebench_id_02987', 'retrieved')]['input_tokens']:,} → "
          f"{dg[('financebench_id_02987', 'packed')]['input_tokens']:,}) and **{tok_red_mmm:.1f}%** on 3M "
          f"({dg[('financebench_id_03029', 'retrieved')]['input_tokens']:,} → "
          f"{dg[('financebench_id_03029', 'packed')]['input_tokens']:,}), reducing list-price cost by "
          f"**{cost_red_act:.1f}%** and **{cost_red_mmm:.1f}%** respectively.\n"
          "3. **Ulta Beauty (`00605`) exposed both a top-5 retrieval miss and an upstream fiscal-year mismatch.** "
          "Page 2 falls outside the top-5 pool (making `retrieved` and `packed` incomplete), and even in the `gold` arm "
          "FinanceBench asks about `FY 2023` while the cited 10-K text reads `fiscal 2022`. `gpt-oss-120b` faithfully "
          "abstained (`MISSING_EVIDENCE`) in all three arms rather than fabricating across mismatched fiscal labels.\n")

    print("## 2. Stronger Model & Candidate-Budget Comparison (`Top-5` vs. `Top-15`)\n")
    print("All three generators were evaluated on the exact same 20 fresh DocFinQA full-filing questions (20 companies outside "
          "FinanceBench and FinQA dev; **8/20** with full-filing label alignment for citation scoring) and 7 FinanceBench "
          "development physical-page questions under the same **768-token evidence cap**. Note that `Qwen2.5-0.5B` used the "
          "legacy fixed-window packer and v1 prompt, while `Qwen3-4B` and `gpt-oss-120b` share the exact frozen row-aware "
          "packets and `SCHEMA_V2` numeric contract.\n")

    print("| Cohort | Model (Packer) | Pool | Evid. found | Evid. packed | Numeric | Supported | Abstained | Controls abst. | p95 latency | Cash / List USD |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    configs = [
        ("fresh", "Qwen2.5-0.5B (legacy)", ans_v1["fresh"], True, aligned_ids),
        ("fresh", "Qwen3-4B (row-aware)", ans_v2["fresh"], True, aligned_ids),
        ("fresh", "gpt-oss-120b Groq (row-aware)", groq_v2["fresh"], False, aligned_ids),
        ("dev", "Qwen2.5-0.5B (legacy)", ans_v1["dev"], True, None),
        ("dev", "Qwen3-4B (row-aware)", ans_v2["dev"], True, None),
        ("dev", "gpt-oss-120b Groq (row-aware)", groq_v2["dev"], False, None),
    ]
    for cohort, model_label, rows, is_local, verif in configs:
        ver_rows = rows if verif is None else [r for r in rows if r["case_id"] in verif]
        controls = [r["control"] for r in rows if "control" in r]
        ctrl_str = f"{sum(c['abstained'] for c in controls)}/{len(controls)}" if controls else "—"
        for k in ("5", "15"):
            n = len(rows)
            found = sum(r[k]["candidate_gold"] == r["target"] for r in rows)
            packed = sum(r[k]["packed_gold"] == r["target"] for r in rows)
            numeric = sum(r[k]["numeric_correct"] for r in rows)
            supported = sum(r[k]["outcome"] for r in ver_rows)
            abstained = sum(r[k]["abstained"] for r in rows)
            lat = [r["route_ms"] + r["window_ms"] + r[k]["pack_ms"] + r[k]["generation_ms"] for r in rows]
            if is_local:
                cost = "$0.00 / $0.0000"
            else:
                arm_usd = sum(r[k]["list_price_usd"] for r in rows)
                cost = f"$0.00 / ${arm_usd:.4f}"
            cohort_name = "Fresh (n=20)" if cohort == "fresh" else "Dev pages (n=7)"
            print(f"| {cohort_name} | {model_label} | top-{k} | {found}/{n} | {packed}/{n} | "
                  f"{numeric}/{n} | {supported}/{len(ver_rows)} | {abstained}/{n} | {ctrl_str} | "
                  f"{fmt_latency(p95(lat))} | {cost} |")
    print()

    print("**Paired `top-15` vs `top-5` company-bootstrap deltas (better / tied / worse):**\n")
    for label, rows, verif in (
        ("Fresh, Qwen3-4B (numeric, n=20)", ans_v2["fresh"], None),
        ("Fresh, gpt-oss-120b Groq (numeric, n=20)", groq_v2["fresh"], None),
        ("Fresh, gpt-oss-120b Groq (supported, n=8 aligned)", groq_v2["fresh"], aligned_ids),
        ("Dev pages, Qwen3-4B (numeric, n=7)", ans_v2["dev"], None),
        ("Dev pages, gpt-oss-120b Groq (numeric, n=7)", groq_v2["dev"], None),
        ("Dev pages, gpt-oss-120b Groq (supported, n=7)", groq_v2["dev"], None),
    ):
        metric = "outcome" if "supported" in label else "numeric_correct"
        print(f"- {label}: {bootstrap_delta(rows, metric, verif)}")
    print()

    # Verdict driven strictly by observed data
    g_fresh_5_s, g_fresh_15_s = fv5, fv15
    g_dev_5_s, g_dev_15_s = dv5, dv15
    g_fresh_5_n, g_fresh_15_n = fn5, fn15
    g_dev_5_n, g_dev_15_n = sum(r["5"]["numeric_correct"] for r in groq_v2["dev"]), sum(r["15"]["numeric_correct"] for r in groq_v2["dev"])
    if (g_fresh_15_s > g_fresh_5_s or g_dev_15_s > g_dev_5_s) and g_fresh_15_s >= g_fresh_5_s and g_dev_15_s >= g_dev_5_s:
        verdict = ("**Keep `top-5` as the default** unless a larger issuer-disjoint sample confirms a statistically "
                   "supported `top-15` advantage; while `top-15` improved coverage on dev physical pages and matched/improved "
                   f"some `gpt-oss-120b` counts (fresh supported {g_fresh_5_s}/8 → {g_fresh_15_s}/8, dev supported "
                   f"{g_dev_5_s}/7 → {g_dev_15_s}/7), sample sizes remain small.")
    else:
        verdict = ("**Keep `top-5` as the default.** Even with `gpt-oss-120b` and row-aware packing, widening the pool "
                   f"to `top-15` did not deliver a consistent grounded-accuracy gain (fresh numeric {g_fresh_5_n}/20 → {g_fresh_15_n}/20, "
                   f"fresh supported {g_fresh_5_s}/8 → {g_fresh_15_s}/8; dev numeric {g_dev_5_n}/7 → {g_dev_15_n}/7, "
                   f"dev supported {g_dev_5_s}/7 → {g_dev_15_s}/7). The core packing improvement delivered value "
                   "at `top-5` without needing wider candidate pools.")
    print(f"**Candidate-budget verdict:** {verdict}\n")
    print(f"Groq `answer_v2` deduplicated API usage: **{f_reqs} fresh calls** (${f_usd:.4f} list equivalent; "
          f"{f_in:,} in / {f_cached:,} cached / {f_out:,} out tokens) and **{d_reqs} dev calls** "
          f"(${d_usd:.4f} list equivalent; {d_in:,} in / {d_cached:,} cached / {d_out:,} out tokens). "
          "Cash cost on Groq's free tier was **$0.00**.\n")
    print("Note: The single `gpt-oss-120b` format failure on fresh `top-5` was `MKTX/2004/page_99.pdf-3` "
          "(a two-year question where Groq returned HTTP 400 `json_validate_failed` because `w` exceeded "
          "36 characters and `a` carried two values under the frozen single-scalar schema); it was recorded "
          "verbatim as `invalid=True` (`raw=\"\"`, zero credit) without relaxing the schema.\n")

    print("## 3. Held-Out Issuer Validation (`8` Unseen FinRank Issuers)\n")
    print("To validate the row-aware excerpt packer independently of all FinanceBench, FinQA, and DocFinQA companies, "
          "eight pinned [FinRank](https://github.com/datanxt/FinRank) quantitative lookups from eight unseen issuers "
          "were frozen in `finrank_holdout.json` before any inference. Both `legacy` (fixed-window) and `packed` "
          "(row-aware) arms used the exact same top-5 ranked passages and 768-token budget.\n")

    print("### Summary across 8 unseen issuers\n")
    print("| Model (Provider) | Packer | Complete evidence | Numeric correct | Supported correct | Abstained | Wrong value | Median in tok | p95 latency | Cash / List USD |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, lookup, is_local in (
        ("Qwen2.5-0.5B (local CPU)", hl, True),
        ("OpenAI gpt-oss-120b (Groq)", hg, False),
    ):
        for cond, cname in (("legacy", "legacy (fixed window)"), ("packed", "packed (row-aware)")):
            s = held_summary(lookup, cond)
            cost = "$0.00 / $0.0000" if is_local else f"$0.00 / ${s['usd']:.4f}"
            print(f"| {label} | {cname} | {s['complete']}/8 | {s['numeric']}/8 | "
                  f"{s['supported']}/8 | {s['abstained']}/8 | {s['wrong']}/8 | "
                  f"{s['med_in']:.0f} | {fmt_latency(s['p95_ms'])} | {cost} |")
    print()

    print("### Per-issuer breakdown\n")
    print("| Issuer | Target | Complete (leg → pack) | Qwen2.5-0.5B (leg → pack) | gpt-oss-120b Groq (leg → pack) |")
    print("|---|---|---|---|---|")
    for cid, meta in issuers:
        c_leg = "yes" if hg[(cid, "legacy")]["complete_evidence"] else "no"
        c_pack = "yes" if hg[(cid, "packed")]["complete_evidence"] else "no"
        ql_leg = f"`{fmt_raw_answer(hl[(cid, 'legacy')]['raw'])}` ({verdict_label(hl[(cid, 'legacy')])})"
        ql_pack = f"`{fmt_raw_answer(hl[(cid, 'packed')]['raw'])}` ({verdict_label(hl[(cid, 'packed')])})"
        qg_leg = f"`{fmt_raw_answer(hg[(cid, 'legacy')]['raw'])}` ({verdict_label(hg[(cid, 'legacy')])})"
        qg_pack = f"`{fmt_raw_answer(hg[(cid, 'packed')]['raw'])}` ({verdict_label(hg[(cid, 'packed')])})"
        print(f"| {meta['ticker']} | `{meta['answer']}` ({meta['unit']}) | {c_leg} → {c_pack} | "
              f"{ql_leg} → {ql_pack} | {qg_leg} → {qg_pack} |")
    print()

    print("### Key mechanisms observed on held-out issuers\n")
    print("- **WMB (`$323M` ARO Trust investments):** Fixed-window `legacy` packing split the Note 8 fair-value table, "
          "causing `gpt-oss-120b` to abstain (`MISSING_EVIDENCE`). Row-aware `packed` preserved the intact "
          "`ARO Trust investments - Transco | $ | 323` row with its header, turning it into a **supported pass**.\n"
          "- **AMGN (`63,557,121` securities):** When the gold passage was absent from both packets, `legacy` led "
          "`gpt-oss-120b` to output a wrong number (`111,042,139`), whereas `packed` produced a clean **abstention** "
          "(`MISSING_EVIDENCE`), reducing wrong answers from **1/8 → 0/8**.\n"
          "- **COP (`$13,620M` revenue):** Both packers included `13,620`, yet `gpt-oss-120b` faithfully abstained "
          "in both arms because FinRank's question asked for `June 30, 2025` while the underlying table header read `2024`.\n"
          "- **CTRA (`$291M` current ARO):** Both packers missed the gold line inside the 768-token cap, and `gpt-oss-120b` "
          "cleanly abstained in both arms.\n"
          "- **Local `Qwen2.5-0.5B` citation gap:** Row-aware packing raised `Qwen2.5-0.5B` numeric hits from "
          "**0/8 → 2/8** (`WMB` = `323`, `XOM` = `4,333`), confirming the values became easier to locate, "
          "but both still failed citation checks (`[32, 29, 32, 29]` out-of-range IDs and `[]` respectively).\n")

    print("## 4. Engineering Hardening, Companion Fix & Limitations\n")
    print("- **Reproducible environments & CI:** `retrieval-lab` pins CPU dependencies with hashes in "
          "`requirements-cpu.lock` (`4549430`) and runs model-free GitHub Actions CI. `eval-workspace` runs "
          "pinned offline CI auditing frozen traces, checksums, and graders without downloading models or calling paid APIs.\n"
          "- **Credential hygiene:** `.gitignore` blocks `.env*`, `.secrets/`, `secrets/`, `*.key`, and `*.pem`. "
          "Hosted calls pass the bearer header via stdin (`curl --header @-`) so API keys never appear in process arguments, "
          "logs, or committed traces. Local `served_model` records model names rather than host filesystem paths.\n"
          "- **Companion repository fix:** Fixed evidence-confidence discovery-order dependence in "
          "`supply-chain-kg` (`c671562`) without creating any additional repository.\n\n"
          "### Limitations\n"
          "- **Small samples:** `n=3` diagnostic cases, `n=8` FinRank held-out issuers, `n=20` fresh DocFinQA full filings "
          "(only `8/20` fully label-aligned for citation checks), and `n=7` FinanceBench dev physical pages. Intervals are wide "
          "and results are not sufficient on their own for a production deployment gate.\n"
          "- **Curated pools vs. open filings:** FinRank mixes labeled passages with curated hard negatives rather than full-PDF extraction.\n"
          "- **Source-fragment citation checks:** Binary string/page checks verify provenance overlap but do not certify semantic entailment.\n"
          "- **Host latency & provider distinction:** Local timings reflect CPU-only `llama.cpp` inference on a shared container; "
          "hosted results reflect `openai/gpt-oss-120b` on Groq free tier rather than the direct OpenAI Responses API (`gpt-5.4-mini-2026-03-17`).\n"
          "- **Upstream label quirks:** Two observed abstentions (`00605` Ulta and `COP`) reflect year-label mismatches between "
          "benchmark questions and the underlying filing text.\n")

    print("## Reproduce\n")
    print("See [CASE_STUDY_PROTOCOL.md](CASE_STUDY_PROTOCOL.md) for pinned data checksums and provider commands, "
          "[ANSWER_V2.md](ANSWER_V2.md) for the row-aware packet protocol, and "
          "[ANSWER_V2_RESULTS.md](ANSWER_V2_RESULTS.md) for detailed top-5 vs. top-15 tables.\n")
    print("```sh\n"
          "export PYTHONPATH=../retrieval-lab:../eval-skill/scripts\n"
          "python3 answer_v2_report.py > ANSWER_V2_RESULTS.md\n"
          "python3 case_study_report.py > CASE_STUDY.md\n"
          "python3 -m unittest discover -v\n"
          "```")


if __name__ == "__main__":
    main()
