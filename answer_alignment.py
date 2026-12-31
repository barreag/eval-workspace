"""Check citation-label alignment before assigning a supported-answer denominator."""
import json
from pathlib import Path
from answer_cases import fresh_cases
from answer_eval import coverage, expected


def main():
    alignment = {}
    for case in fresh_cases():
        labels = expected(case)
        aligned = coverage(case, [{"page": i, "text": t} for i, t in enumerate(case["units"])])
        alignment[case["case_id"]] = dict(expected=sorted(labels), aligned=sorted(aligned))
    Path("results/answer_label_alignment.json").write_text(json.dumps(alignment, indent=2) + "\n")


if __name__ == "__main__":
    main()
