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


class FinancialCitationTests(unittest.TestCase):
    def check(self, source, values, expression="x1", *, percent=False, contract=None):
        raw = json.dumps(dict(expression=expression, percent=percent, operands=[
            dict(value=value, quote=quote, excerpt_id=1) for value, quote in values
        ]))
        return check_output(raw, [{"id": 1, "text": source}], contract=contract)

    def test_accounting_parentheses_preserve_the_negative_sign(self):
        for source in ("Operating loss (237)", "Operating loss ($ 237)", "Operating loss $(237)"):
            with self.subTest(source=source):
                self.assertEqual(self.check(source, [("-237", source)]), ({"a": "-237", "c": [1]}, None))
                self.assertEqual(self.check(source, [("237", source)]), (MISSING, "source_sign_mismatch"))

    def test_clipped_quote_cannot_remove_a_sign_or_parenthesis(self):
        for source in ("Operating loss (237)", "Operating loss −237"):
            self.assertEqual(self.check(source, [("237", source[:-1])])[0], MISSING)
        self.assertEqual(self.check("Operating loss (237)", [("237", "Operating loss (237")])[0], MISSING)

    def test_parenthesized_percentage_is_a_negative_percentage(self):
        source = "Operating margin (2.5%)"
        out = self.check(source, [("-2.5%", source)], percent=True)
        self.assertEqual(out, ({"a": "-2.5%", "c": [1]}, None))
        self.assertEqual(self.check(source, [("-2.5", source)])[1], "source_unit_mismatch")

    def test_lookup_checks_row_year_scale_and_final_sign(self):
        source = ("Statements of Operations | In thousands | Years ended December 31 | 2024 | 2023\n"
                  "Operating loss | (237) | (410)\nNet loss | (237) | (901)")
        request = dict(operation="lookup", output_unit="usd_millions", report_currency="USD",
                       operands=[{"metric": "Operating loss", "year": 2024}])
        right = [("-237", "Operating loss | (237) | (410)")]
        result = self.check(source, right, "x1 / 1000", contract=request)
        self.assertEqual(result, ({"a": "-0.237", "c": [1]}, None))
        self.assertEqual(self.check(source, right, "x1", contract=request)[1], "result_calculation_mismatch")
        self.assertEqual(self.check(source, right, "-x1 / 1000", contract=request)[1],
                         "result_calculation_mismatch")
        self.assertEqual(self.check(source, [("-237", "Net loss | (237) | (901)")],
                                    "x1 / 1000", contract=request)[1], "source_metric_mismatch")
        self.assertEqual(self.check(source, [("-410", right[0][1])], "x1 / 1000", contract=request)[1],
                         "source_period_mismatch")
        self.assertEqual(self.check(source.replace("In thousands", "Amounts reported"),
                                    right, "x1 / 1000", contract=request)[1], "source_unit_unresolved")

    def test_known_label_under_an_interim_header_is_not_annual_evidence(self):
        source = "In millions | Three months ended September 30 | 2024 | 2023\nRevenue | 120 | 100"
        request = dict(operation="lookup", output_unit="usd_millions", report_currency="USD",
                       operands=[{"metric": "Revenue", "year": 2024}])
        self.assertEqual(self.check(source, [("120", "Revenue | 120 | 100")], contract=request)[1],
                         "source_cell_unresolved")

    def test_multi_year_percentage_checks_operand_years_and_result_units(self):
        source = "In millions | Years ended December 31 | 2024 | 2023 | 2022\nRevenue | 120 | 100 | 88"
        quote = "Revenue | 120 | 100 | 88"
        request = dict(operation="growth", output_unit="percent", report_currency="USD",
                       operands=[{"metric": "Revenue", "year": 2024}, {"metric": "Revenue", "year": 2023}])
        correct = [("120", quote), ("100", quote)]
        result = self.check(source, correct, "(x1 - x2) / x2 * 100", contract=request, percent=True)
        self.assertEqual(result, ({"a": "20%", "c": [1]}, None))
        self.assertEqual(self.check(source, correct[::-1], "(x2 - x1) / x1 * 100", contract=request,
                                    percent=True), result)
        self.assertEqual(self.check(source, [("88", quote), ("100", quote)], "(x1 - x2) / x2 * 100",
                                    contract=request, percent=True)[1], "source_period_mismatch")
        self.assertEqual(self.check(source, correct, "(x1 - x2) / x2 * 100", contract=request)[1],
                         "result_unit_mismatch")
