"""Summarize paired answer traces and replay the shared router's decisions."""
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

from answer_cases import read_lines
from evaldesign.hillclimb import paired_bootstrap


def p95(values):
    return sorted(values)[ceil(.95 * len(values)) - 1]


def show(rows, name, alignment=None):
    print(f"## {name}\n")
    print(f"{len(rows)} paired questions across {len({r['group_id'] for r in rows})} companies.\n")
    verifiable = rows if alignment is None else [
        row for row in rows if alignment[row["case_id"]]["aligned"] == alignment[row["case_id"]]["expected"]
    ]
    if alignment is not None:
        print(f"All evidence labels aligned somewhere in the full filing for {len(verifiable)}/{len(rows)} "
              "questions. The remainder still receive a numeric score. They are unscored for "
              "annotation-backed citation quality. Evidence coverage counts below are lower bounds.\n")
    print("| Candidate pool | All evidence available | All evidence packed | Numeric correct | "
          "Supported correct | Abstained | Format failures | Median evidence tokens | p95 s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in ("5", "15"):
        total = len(rows)
        responses = [row[key] for row in rows]
        candidates = sum(row[key]["candidate_gold"] == row["target"] for row in rows)
        packed = sum(row[key]["packed_gold"] == row["target"] for row in rows)
        correct = sum(a["numeric_correct"] for a in responses)
        supported = sum(r[key]["outcome"] for r in verifiable)
        abstained = sum(a["abstained"] for a in responses)
        invalid = sum(a["invalid"] for a in responses)
        counts = (f"{candidates}/{total} | {packed}/{total} | {correct}/{total} | "
                  f"{supported}/{len(verifiable)} | {abstained}/{total} | {invalid}/{total}")
        latency = [(r["route_ms"] + r["window_ms"] + r[key]["pack_ms"] + r[key]["generation_ms"]) / 1000
                   for r in rows]
        print(f"| {key} | {counts} | {median(a['evidence_tokens'] for a in responses):.0f} "
              f"| {p95(latency):.2f} |")
    outcomes = [{r["case_id"]: dict(group_id=r["group_id"], outcome=r[k]["outcome"]) for r in verifiable}
                for k in ("5", "15")]
    diffs = [r["15"]["outcome"]-r["5"]["outcome"] for r in verifiable]
    if len({r["group_id"] for r in verifiable}) >= 2 and any(diffs):
        interval = paired_bootstrap(*outcomes, n_bootstrap=10000, seed=42)
        lo, hi = interval["ci"]
        print(f"\nSupported accuracy change was {100*interval['delta']:+.2f} pp "
              f"(95% company-bootstrap interval {100*lo:+.2f} to {100*hi:+.2f} pp).")
    print(f"\nSupported answer better / tied / worse was "
          f"{diffs.count(1)} / {diffs.count(0)} / {diffs.count(-1)}.\n")
    controls = [r["control"] for r in rows if "control" in r]
    if controls:
        print(f"Empty-context controls abstained in {sum(a['abstained'] for a in controls)}/{len(controls)} "
              "cases.\n")
    for label, escalates in (
        ("Shared runtime router", lambda r: r["route"]["action"] == "escalate"),
        ("Top-five abstention or invalid citation IDs", lambda r: r["5"]["abstained"] or not r["5"]["valid_cites"]),
    ):
        deferred = [r for r in rows if escalates(r)]
        score = sum(r["15" if escalates(r) else "5"]["outcome"] for r in verifiable)
        scored_deferred = [r for r in verifiable if escalates(r)]
        wins = sum(r["15"]["outcome"] > r["5"]["outcome"] for r in scored_deferred)
        losses = sum(r["15"]["outcome"] < r["5"]["outcome"] for r in scored_deferred)
        print(f"- {label} selected the wider response on {len(deferred)}/{len(rows)} questions. "
              f"Supported correct was {score}/{len(verifiable)} with {wins} recoveries and {losses} regressions.")
    print()


def main():
    print("# Paired answer benchmark\n")
    for name, label in (("fresh", "Fresh companies with full-filing text"),
                        ("dev", "FinanceBench development physical pages")):
        rows = read_lines(Path("results", f"answer_{name}.jsonl"))
        alignment = (json.loads(Path("results/answer_label_alignment.json").read_text())
                     if name == "fresh" else None)
        show(rows, label, alignment)
    print("Latency includes warm retrieval, excerpt selection, and local inference. "
          "Model loading, filing parsing, and index construction are excluded.")
    print("The router rows replay observed paired answers. They use no hypothetical success rate.")
    probe_path = Path("results/answer_model_probe.jsonl")
    if probe_path.exists():
        probe = read_lines(probe_path)
        print("\n## Larger-generator diagnostic\n")
        print(f"Qwen2.5-1.5B replayed {len(probe)} fresh pairs selected because both 0.5B prompts "
              "contained every matched evidence fragment. The run used the same packed prompts.")
        print("\n| Candidate pool | Numeric correct | Supported correct |")
        print("|---|---:|---:|")
        for k in ("5", "15"):
            correct = sum(r[k]["numeric_correct"] for r in probe)
            supported = sum(r[k]["outcome"] for r in probe)
            print(f"| {k} | {correct}/{len(probe)} | {supported}/{len(probe)} |")


if __name__ == "__main__":
    main()
