import json
import unittest

from dspy_answer import MISSING, check_output


class CitedCalculatorTest(unittest.TestCase):
    excerpts = [
        {"id": 1, "text": "Sales 2024 125; Sales 2023 100"},
        {"id": 2, "text": "Operating costs 2024 12,500"},
    ]

    def check(self, expression, operands, percent=False):
        raw = json.dumps(dict(expression=expression, operands=[
            dict(value=value, quote=quote, excerpt_id=excerpt) for value, quote, excerpt in operands
        ], percent=percent))
        return check_output(raw, self.excerpts)

    def test_calculation_uses_both_cited_operands(self):
        result, reason = self.check("(x1/x2-1)*100", [
            ("125", "Sales 2024 125", 1), ("100", "Sales 2023 100", 1)
        ], percent=True)
        self.assertEqual(result, {"a": "25%", "c": [1]})
        self.assertIsNone(reason)

    def test_two_period_average(self):
        result, reason = self.check("(x1+x2)/2", [
            ("125", "Sales 2024 125", 1), ("100", "Sales 2023 100", 1),
        ])
        self.assertEqual(result, {"a": "112.5", "c": [1]})
        self.assertIsNone(reason)

    def test_rejects_a_number_absent_from_the_quote(self):
        result, reason = self.check("x1", [("12", "Operating costs 2024 12,500", 2)])
        self.assertEqual(result, MISSING)
        self.assertEqual(reason, "number_not_in_quote")

    def test_rejects_wrong_excerpt_id(self):
        result, reason = self.check("x1", [("125", "Sales 2024 125", 2)])
        self.assertEqual(result, MISSING)
        self.assertEqual(reason, "quote_not_in_excerpt")

    def test_rejects_unapproved_formula_syntax_and_uncited_result(self):
        for formula in ("x1**2", "x1 / (1-1)", "sum(x1)", "100"):
            with self.subTest(formula=formula):
                result, reason = self.check(formula, [("125", "Sales 2024 125", 1)])
                self.assertEqual(result, MISSING)
                self.assertEqual(reason, "invalid_formula")

    def test_empty_inputs_return_explicit_abstention(self):
        self.assertEqual(self.check("", []), (MISSING, "model_abstained"))
