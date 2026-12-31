"""Replay full-evidence fresh pairs with a stronger checkpoint on the same server API."""
import json
from pathlib import Path

from answer_cases import fresh_cases, read_lines
from answer_eval import evaluate, selected_windows


def main():
    rows = read_lines("results/answer_fresh.jsonl")
    cases = {r["case_id"]: r for r in fresh_cases()}
    out = Path("results/answer_model_probe.jsonl")
    done = {r["case_id"] for r in read_lines(out)} if out.exists() else set()
    for row in rows:
        case_id = row["case_id"]
        if case_id in done or not all(row[k]["packed_gold"] == row["target"] for k in ("5", "15")):
            continue
        case = cases[case_id]
        windows = selected_windows(case["question"], case["units"], row["15"]["candidate_units"])
        completions = {}
        record = dict(case_id=case_id, group_id=case["group_id"], target=row["target"])
        for k in ("5", "15"):
            result = evaluate(case, row[k]["candidate_units"], windows, completions)
            assert {str(i): p for i, p in result["excerpt_ids"].items()} == row[k]["excerpt_ids"]
            assert result["evidence_tokens"] == row[k]["evidence_tokens"]
            record[k] = result
        with out.open("a") as stream:
            print(json.dumps(record), file=stream)
        print(f"Completed larger-model probe for {case_id}", flush=True)


if __name__ == "__main__":
    main()
