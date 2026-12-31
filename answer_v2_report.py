"""Summarize old versus new packets, and score the paired stronger-model tests."""
import json
from pathlib import Path
from statistics import mean

from answer_cases import ROOT, dev_cases, read_lines
from answer_eval import anchor_text, selected_windows
from answer_report import show
from evaldesign.hillclimb import paired_bootstrap


def paired_difference(rows, metric, label="Numeric"):
    arms = [{r["case_id"]: dict(group_id=r["group_id"], outcome=int(r[k][metric])) for r in rows}
            for k in ("5", "15")]
    values = [int(r["15"][metric]) - int(r["5"][metric]) for r in rows]
    interval = paired_bootstrap(*arms, n_bootstrap=10000, seed=42)
    lo, hi = interval["ci"]
    print(f"{label} top-15 change was {100*mean(values):+.2f} pp "
          f"(95% company-bootstrap interval {100*lo:+.2f} to {100*hi:+.2f} pp). "
          f"Better / tied / worse was {values.count(1)} / {values.count(0)} / {values.count(-1)}.\n")


def hosted_cost_summary(rows):
    """Count token usage and list-price estimates once per actual API call."""
    unique_calls = 0
    inp = out = cached = 0
    usd = 0.0
    for r in rows:
        keys = ("5", "15", "control") if "control" in r else ("5", "15")
        for k in keys:
            arm = r[k]
            if not arm.get("reused_identical_prompt", False):
                unique_calls += 1
                inp += arm["input_tokens"]
                out += arm["output_tokens"]
                cached += arm["cached_tokens"]
                usd += arm["list_price_usd"]
    print(f"Groq free-tier cash cost: **$0.00** ({unique_calls} API requests; "
          f"{inp:,} input / {cached:,} cached / {out:,} output tokens; "
          f"list-price equivalent **${usd:.4f}** total, ${usd/unique_calls:.5f}/request).\n")


def anchor_audit(prior, current):
    anchors = json.loads(Path("passage_anchors.json").read_text())
    cases = {r["case_id"]: r for r in dev_cases()}
    print("## Previously reviewed evidence fragments\n")
    print("| Case | Top 5, old → new | Top 15, old → new |\n|---|---:|---:|")
    for cid in sorted(anchors.keys() & current.keys()):
        case = cases[cid]
        old = prior[cid]
        new = current[cid]
        windows = selected_windows(case["question"], case["units"], old["15"]["candidate_units"])
        counts = []
        expected = sum(len(a) for a in anchors[cid].values())
        for k in ("5", "15"):
            old_packet = [w for w in windows if str(w["id"]) in old[k]["excerpt_ids"]]
            new_packet = new[k]["excerpts"]
            matches = []
            for packet in (old_packet, new_packet):
                matched = 0
                for page, spans in anchors[cid].items():
                    texts = [anchor_text(e["text"]) for e in packet if e["page"] == int(page)]
                    matched += sum(any(anchor_text(s) in t for t in texts) for s in spans)
                matches.append(matched)
            counts.append(f"{matches[0]}/{expected} → {matches[1]}/{expected}")
        print(f"| {cid} | {counts[0]} | {counts[1]} |")
    print()


def main():
    print("# Row-aware excerpts and stronger-generator replay\n")
    alignment = json.loads(Path("results/answer_label_alignment.json").read_text())
    print("Both current local arms use Qwen3-4B-Instruct-2507 and up to 768 evidence tokens. "
          "The candidate ordering is fixed to the first answer benchmark. The numeric comparison "
          "uses all cases. Citation-backed rates use only independently matched labels.\n")
    print("## Evidence packing before inference\n")
    print("| Cohort and pool | Complete packet, old → new |")
    print("|---|---:|")
    prepared = {}
    for name, label in (("fresh", "Full filing"), ("dev", "Physical page")):
        old = {r["case_id"]: r for r in read_lines(f"results/answer_{name}.jsonl")}
        new = {r["case_id"]: r for r in read_lines(ROOT / f"answer_v2_{name}_packets.jsonl")}
        assert set(old) == set(new)
        prepared[name] = old, new
        for k in ("5", "15"):
            before = sum(r[k]["packed_gold"] == r["target"] for r in old.values())
            after = sum(r[k]["packed_gold"] == r["target"] for r in new.values())
            print(f"| {label}, top {k} | {before}/{len(old)} → {after}/{len(new)} |")
    print()
    anchor_audit(*prepared["dev"])
    for name, label in (("fresh", "Full filings"), ("dev", "Development physical pages")):
        rows = read_lines(f"results/answer_v2_{name}.jsonl")
        assert {r["case_id"] for r in rows} == set(prepared[name][1])
        show(rows, f"Qwen3-4B-Instruct-2507 — {label}", alignment if name == "fresh" else None)
        paired_difference(rows, "numeric_correct", "Numeric")

    groq_paths = {n: Path(f"results/answer_v2_{n}_groq.jsonl") for n in ("fresh", "dev")}
    if all(p.exists() for p in groq_paths.values()):
        groq_sets = {n: read_lines(p) for n, p in groq_paths.items()}
        if all({r["case_id"] for r in groq_sets[n]} == set(prepared[n][1]) for n in ("fresh", "dev")):
            print("## OpenAI gpt-oss-120b on Groq (same frozen row-aware packets)\n")
            print("Reported separately from direct OpenAI Responses API calls. "
                  "Both arms use `openai/gpt-oss-120b` on Groq's free tier with identical "
                  "evidence packets, schema, and scoring checks.\n")
            for name, label in (("fresh", "Full filings"), ("dev", "Development physical pages")):
                rows = groq_sets[name]
                show(rows, f"OpenAI gpt-oss-120b (Groq) — {label}", alignment if name == "fresh" else None)
                paired_difference(rows, "numeric_correct", "Numeric")
                hosted_cost_summary(rows)
            print("Note: Groq HTTP 400 `json_validate_failed` responses (when the model fails the frozen "
                  "`SCHEMA_V2` single-scalar constraint) are recorded as `invalid=True` with zero credit "
                  "and counted in Format failures.\n")

    print("Local latency includes real paired prefix-cache reuse on a shared CPU and is descriptive. "
          "It excludes model load and index build. Hosted latency reflects remote Groq inference "
          "time per request. The old Qwen2.5-0.5B benchmark used a different generator and calculation "
          "prompt; its answer scores cannot isolate the packing effect alone.")


if __name__ == "__main__":
    main()
