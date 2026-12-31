"""Cheap grader and provider checks that never call paid APIs."""
import unittest

from case_study_eval import dollar_estimate, extract, request_body, score


class CaseStudyChecks(unittest.TestCase):
    def test_citations_cover_each_source_operand(self):
        case = {"answer":"25%", "anchors":{"1":["Sales 20"], "2":["Profit 5"]}}
        packet = [{"id":1, "page":1, "text":"Sales 20"}, {"id":2, "page":2, "text":"Profit 5"}]
        self.assertEqual(score(case, packet, '{"a":"25%","c":[1,2]}')["outcome"], 1)
        self.assertEqual(score(case, packet, '{"a":"25%","c":[2]}')["outcome"], 0)
        self.assertEqual(score(case, packet, '{"a":"25%","c":[1,2,3]}')["outcome"], 0)
        self.assertTrue(score(case, packet, '{"a":"MISSING_EVIDENCE","c":[]}')["abstained"])

    def test_same_visible_input_and_usage_fields(self):
        openai = request_body("openai", "How much?", "[1] total")
        groq = request_body("groq", "How much?", "[1] total")
        self.assertEqual(openai["input"], groq["messages"])
        self.assertFalse(openai["store"])
        self.assertEqual(openai["text"]["format"]["schema"],
                         groq["response_format"]["json_schema"]["schema"])
        response = {"output":[{"type":"reasoning"},
                              {"type":"message","content":[{"type":"output_text","text":"sample"}]}],
                    "usage":{"input_tokens":1000,"input_tokens_details":{"cached_tokens":500},
                             "output_tokens":100}}
        self.assertEqual(extract("openai", response), ("sample", 1000, 100, 500))
        self.assertAlmostEqual(dollar_estimate("openai", 1000, 100, 500), 0.0008625)
