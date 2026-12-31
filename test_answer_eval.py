import unittest

from answer_eval import anchor_match, anchor_text, coverage, numeric_correct
from answer_cases import filing_units


class AnswerChecks(unittest.TestCase):
    def test_numbers(self):
        self.assertTrue(numeric_correct("147.6", "$147.60"))
        self.assertTrue(numeric_correct("1.94%", "2%"))
        self.assertFalse(numeric_correct("-147.6", "147.6"))
        self.assertFalse(numeric_correct("2024 revenue was 30", "30"))
        self.assertFalse(numeric_correct("MISSING_EVIDENCE", "0"))

    def test_evidence(self):
        anchor = {"label": "Capital expenditures", "values": ["$ 1,577", "1,373", "1,420"]}
        self.assertTrue(anchor_match(anchor, anchor_text("Capital expenditures (1,577) (1,373).")))
        self.assertFalse(anchor_match(anchor, anchor_text("Operating expenses (1,577) (1,373).")))
        self.assertFalse(anchor_match(anchor, anchor_text("Capital expenditures 1,329 1,202.")))
        self.assertEqual(coverage({"gold_pages": [7]}, [{"page": 6, "text": "example"}]), set())
        self.assertEqual(filing_units("a b c d e f", words=2), ["a b", "c d", "e f"])

    def test_paired_archives(self):
        import json
        from pathlib import Path
        from answer_cases import FINBENCH_TICKERS, read_lines
        from answer_eval import BUDGET

        fresh = read_lines("results/answer_fresh.jsonl")
        dev = read_lines("results/answer_dev.jsonl")
        alignment = json.loads(Path("results/answer_label_alignment.json").read_text())
        self.assertEqual(len(fresh), 20)
        self.assertEqual(len(dev), 7)
        self.assertEqual(len({r["group_id"] for r in fresh}), len(fresh))
        self.assertFalse(FINBENCH_TICKERS & {r["group_id"] for r in fresh})
        self.assertEqual(set(alignment), {r["case_id"] for r in fresh})
        self.assertEqual(sum("control" in r for r in fresh), 4)
        for r in fresh + dev:
            self.assertEqual(r["5"]["candidate_units"], r["15"]["candidate_units"][:5])
            for k in ("5", "15"):
                arm = r[k]
                self.assertLessEqual(arm["evidence_tokens"], BUDGET)
                self.assertLessEqual(len(arm["candidate_units"]), int(k))
                self.assertTrue(set(arm["excerpt_ids"].values()) <= set(arm["candidate_units"]))
                self.assertEqual(arm["outcome"], int(arm["numeric_correct"] and arm["supported"]))
                self.assertTrue(set(arm["packed_gold"]) <= set(arm["candidate_gold"]))
