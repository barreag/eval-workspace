"""Audit the paired benchmark archive independently of model inference."""
import json
from pathlib import Path
import unittest


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


class PairedAnswerAudit(unittest.TestCase):
    def test_full_case_set_and_budgets(self):
        for name in ("fresh", "dev"):
            old = {r["case_id"]: r for r in read(f"results/answer_{name}.jsonl")}
            new = read(f"results/answer_v2_{name}.jsonl")
            self.assertCountEqual([r["case_id"] for r in new], list(old))
            self.assertEqual(len({r["model_sha256"] for r in new}), 1)
            self.assertEqual(len({r["protocol"] for r in new}), 1)
            for row in new:
                base = old[row["case_id"]]
                self.assertEqual(row["target"], base["target"])
                self.assertEqual(row["route"], base["route"])
                self.assertEqual("control" in row, "control" in base)
                for budget in ("5", "15"):
                    arm = row[budget]
                    self.assertEqual(arm["candidate_units"], base[budget]["candidate_units"])
                    self.assertEqual(arm["candidate_gold"], base[budget]["candidate_gold"])
                    self.assertLessEqual(arm["evidence_tokens"], 768)
                    self.assertTrue(set(arm["excerpt_ids"].values()) <= set(arm["candidate_units"]))
                    self.assertTrue(set(arm["packed_gold"]) <= set(arm["candidate_gold"]))
                    self.assertEqual(arm["outcome"], int(arm["numeric_correct"] and arm["supported"]))
                    self.assertRegex(arm["context_sha256"], r"^[a-f0-9]{64}$")
