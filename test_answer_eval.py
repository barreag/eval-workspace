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
