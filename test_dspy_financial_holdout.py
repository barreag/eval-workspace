import unittest

from dspy_financial_holdout import grade_holdout


class HoldoutGraderTests(unittest.TestCase):
    case = {
        "answer": "-237", "anchors": {"5": ["Operating loss", "237"]},
        "contract": {"output_unit": "usd_millions", "report_currency": "USD"},
        "source_operands": [{"metric": "Operating loss", "year": 2024,
                             "unit": "usd_millions", "value": "-237"}],
    }

    def grade(self, table, a="-237"):
        return grade_holdout(self.case, [{"id": 1, "page": 5, "text": table}], {"a": a, "c": [1]})

    def test_correct_value_and_cell_are_both_required(self):
        header = "Years ended December 31 | In millions | 2024 | 2023\n"
        right = header + "Operating loss | (237) | (811)"
        self.assertEqual(self.grade(right)["outcome"], 1)
        self.assertEqual(self.grade(right, "237")["outcome"], 0)
        self.assertEqual(self.grade(right, "-237%")["outcome"], 0)
        self.assertEqual(self.grade(header + "Operating loss | (811) | (237)")["outcome"], 0)
        self.assertEqual(self.grade(header + "Operating loss | (811) | (900)\nNet loss | (237) | (410)")["outcome"], 0)
