"""Summarize paired answer traces and replay the shared router's decisions."""
from math import ceil
from pathlib import Path
from statistics import mean, median

from answer_cases import read_lines
from evaldesign.hillclimb import paired_bootstrap


def p95(values):
    return sorted(values)[ceil(.95 * len(values)) - 1]


def show(rows, name):
    print(f"## {name}\n")
    print(f"{len(rows)} paired questions across {len({r['group_id'] for r in rows})} companies.\n")
    print("| Candidate pool | All evidence available | All evidence packed | Numeric correct | "
          "Supported correct | Abstained | Format failures | Median evidence tokens | p95 s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in ("5", "15"):
        total = len(rows)
        responses = [row[key] for row in rows]
        candidates = sum(row[key]["candidate_gold"] == row["target"] for row in rows)
        packed = sum(row[key]["packed_gold"] == row["target"] for row in rows)
        values = [sum(a[m] for a in responses) for m in ("numeric_correct", "outcome", "abstained", "invalid")]
        counts = " | ".join(f"{n}/{total}" for n in (candidates, packed, *values))
        latency = [(r["route_ms"] + r["window_ms"] + r[key]["pack_ms"] + r[key]["generation_ms"]) / 1000
                   for r in rows]
        print(f"| {key} | {counts} | {median(a['evidence_tokens'] for a in responses):.0f} "
              f"| {p95(latency):.2f} |")
    outcomes = [{r["case_id"]: dict(group_id=r["group_id"], outcome=r[k]["outcome"]) for r in rows}
                for k in ("5", "15")]
    diffs = [r["15"]["outcome"]-r["5"]["outcome"] for r in rows]
    interval = paired_bootstrap(*outcomes, n_bootstrap=10000, seed=42)
    lo, hi = interval["ci"]
    print(f"\nSupported accuracy change was {100*interval['delta']:+.2f} pp "
          f"(95% company-bootstrap interval {100*lo:+.2f} to {100*hi:+.2f} pp). "
          f"Better / tied / worse was {diffs.count(1)} / {diffs.count(0)} / {diffs.count(-1)}.\n")
    controls = [r["control"] for r in rows if "control" in r]
    if controls:
        print(f"Empty-context controls abstained in {sum(a['abstained'] for a in controls)}/{len(controls)} "
              "cases.\n")
    for label, escalates in (
        ("Shared runtime router", lambda r: r["route"]["action"] == "escalate"),
        ("Top-five abstention or invalid citation IDs", lambda r: r["5"]["abstained"] or not r["5"]["valid_cites"]),
    ):
        deferred = [r for r in rows if escalates(r)]
        score = sum(r["15" if escalates(r) else "5"]["outcome"] for r in rows)
        wins = sum(r["15"]["outcome"] > r["5"]["outcome"] for r in deferred)
        losses = sum(r["15"]["outcome"] < r["5"]["outcome"] for r in deferred)
        print(f"- {label} selected the wider response on {len(deferred)}/{len(rows)} questions. "
              f"Supported correct was {score}/{len(rows)} with {wins} recoveries and {losses} regressions.")
    print()


def main():
    print("# Paired answer benchmark\n")
    for name, label in (("fresh", "Fresh companies with full-filing text"),
                        ("dev", "FinanceBench development physical pages")):
        rows = read_lines(Path("results", f"answer_{name}.jsonl"))
        show(rows, label)
    print("Latency includes warm indexing-independent retrieval, excerpt selection, and local model "
          "inference. Model load and filing parsing/index build are excluded.")
    print("The router rows replay observed paired answers. They use no hypothetical success rate.")


if __name__ == "__main__":
    main()
