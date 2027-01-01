"""Summarize paired DSPy answer traces, keeping citation scoring denominators explicit."""
import argparse
from collections import Counter
from math import ceil
from pathlib import Path

from answer_cases import ROOT, read_lines

NAMES = {
    "dev": "FinanceBench development (7 questions, 7 issuers)",
    "fresh": "Archived DocFinQA replay (20 questions, 20 issuers)",
    "new_finqa": "Previously unused FinQA (9 questions, 2 issuers)",
    "controls": "Empty evidence controls (4 questions)",
}
DEFAULT_COHORTS = tuple(NAMES)
NAMES["financial_holdout"] = "Frozen full-filing financial holdout (21 questions, 7 issuers)"
ARMS = {"baseline": "Current prompt", "handwritten": "Handwritten + calculator",
        "optimized": "DSPy + calculator"}


def p95(values):
    values = sorted(values)
    return values[ceil(len(values)*0.95)-1] / 1000


def report(root, cohorts=DEFAULT_COHORTS):
    print("| Cohort | Arm | Grounded correct | Numeric correct | Abstained | Wrong numeric | Invalid | Generation p95 s |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    flips = []
    validations = []
    incomplete = []
    for cohort in cohorts:
        label = NAMES[cohort]
        rows = read_lines(root / f"{cohort}.jsonl")
        by_arm = {arm: {r["case_id"]: r for r in rows if r["arm"] == arm} for arm in ARMS}
        base = by_arm["baseline"]
        for arm, arm_label in ARMS.items():
            if set(base) != set(by_arm[arm]) or not base:
                raise ValueError(f"Incomplete paired results in {cohort}/{arm}")
            signals = list(by_arm[arm].values())
            if any(base[r["case_id"]]["context_sha256"] != r["context_sha256"] for r in signals):
                raise ValueError(f"Different evidence in {cohort}/{arm}")
            scored = [r for r in signals if r["citation_scored"]]
            grounded = f'{sum(r["outcome"] for r in scored)}/{len(scored)}' if scored else "—"
            numeric = sum(r["numeric_correct"] for r in signals)
            abstained = sum(r["abstained"] for r in signals)
            wrong = sum(bool(r["answer"]) and not r["abstained"] and not r["numeric_correct"]
                        for r in signals)
            invalid = sum(r["invalid"] for r in signals)
            tail = p95(r["generation_ms"] for r in signals)
            print(f"| {label} | {arm_label} | {grounded} | {numeric}/{len(signals)} | "
                  f"{abstained} | {wrong} | {invalid} | {tail:.2f} |")
            missing = [r for r in signals if not r["packed_complete"]]
            attempted = [r for r in missing if r["answer"] and not r["abstained"]]
            incomplete.append((cohort, arm, len(missing), len(attempted),
                               sum(not r["numeric_correct"] for r in attempted)))
            if arm != "baseline":
                reasons = Counter(r["validation"] for r in signals if r["validation"])
                for reason, count in sorted(reasons.items()):
                    validations.append((cohort, arm, reason, count))
                for r in scored:
                    old = base[r["case_id"]]
                    if r["outcome"] != old["outcome"]:
                        flips.append((cohort, arm, r["case_id"], old["answer"], r["answer"],
                                      r["validation"], "gain" if r["outcome"] else "loss"))
    print("\n| Cohort | Arm | Case | Baseline | Candidate | Validation | Change |")
    print("|---|---|---|---|---|---|---|")
    for flip in flips:
        print("| " + " | ".join(str(v) if v is not None and v != "" else "—" for v in flip) + " |")
    print("\n| Cohort | Arm | Validation outcome | Count |")
    print("|---|---|---|---:|")
    for validation in validations:
        print("| " + " | ".join(map(str, validation)) + " |")
    print("\n| Cohort | Arm | Packets missing labeled evidence | Numeric answers | Wrong numeric answers |")
    print("|---|---|---:|---:|---:|")
    for item in incomplete:
        print("| " + " | ".join(map(str, item)) + " |")
    print("\n| Stage | Unique requests | Input tokens | Output tokens | List USD |")
    print("|---|---:|---:|---:|---:|")
    calls = read_lines(root / "calls.jsonl")
    for stage in sorted({r["stage"] for r in calls}):
        match = [r for r in calls if r["stage"] == stage]
        print(f'| {stage} | {len(match)} | {sum(r["input_tokens"] for r in match):,} | '
              f'{sum(r["output_tokens"] for r in match):,} | '
              f'${sum(r["list_price_usd"] for r in match):.4f} |')
    print(f'\nUnique requests: {len(calls)}. List price: '
          f'${sum(r["list_price_usd"] for r in calls):.4f}.')
    print(f'Provider schema failures: {sum(r["schema_failed"] for r in calls)}.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "dspy")
    parser.add_argument("--cohorts", nargs="+", choices=NAMES, default=DEFAULT_COHORTS)
    args = parser.parse_args()
    report(args.work_dir, args.cohorts)
