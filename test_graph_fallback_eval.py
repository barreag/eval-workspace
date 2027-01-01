import json
import unittest
from unittest.mock import patch

from graph_fallback_eval import compare, usable
from structured import FieldBM25


class GraphFallbackEvalTests(unittest.TestCase):
    def test_usable_checks_actual_excerpt_ids(self):
        packet = [{"id": 1}]
        self.assertTrue(usable({"a": "24.26", "c": [1]}, packet))
        for value in ({"a": "MISSING_EVIDENCE", "c": []}, {"a": "42", "c": [2]},
                      {"a": "42", "c": [True]}, {"a": "42", "c": [1, 1]}):
            self.assertFalse(usable(value, packet))

    def test_discarded_retry_still_counts_toward_cost_and_latency(self):
        units = ["Revenue\nTotal revenue 91", "Note 2A. Revenue\nTotal revenue 92"]
        case = dict(case_id="fixture", group_id="fixture", question="What was total revenue?",
                    kind="note", answer="91", anchors={"0": ["total revenue", "91"]})
        policy = dict(lexical_depth=5, evidence_tokens=768, risk_weights={"judgment": 1.0},
                      risk_threshold=0.716, min_hop_terms=2, provider="groq", model="test-model")
        answers = [{"a": "91", "c": [1]}, {"a": "MISSING_EVIDENCE", "c": []}]

        def generate(question, context):
            parsed = answers.pop(0)
            return parsed, json.dumps(parsed), 25.0, 100, 20, 0, "test-model"

        with (patch("graph_fallback_eval.search_slot_reserved", return_value=[(0, 1.0)]),
              patch("graph_fallback_eval.graph_answer_fallback", return_value=([1], "risk_threshold", [1]))):
            row = compare(case, (units, FieldBM25(units), 1.0), policy,
                          lambda text: len(text.split()), generate)
        self.assertTrue(row["retried"])
        self.assertFalse(row["graph_selected"])
        self.assertEqual(row["routed"]["pages"], [0])
        self.assertEqual(row["routed"]["outcome"], 1)
        self.assertEqual(row["routed"]["calls"], 2)
        self.assertGreater(row["routed"]["list_price_usd"], row["lexical"]["list_price_usd"])
        self.assertGreaterEqual(row["routed"]["latency_ms"] - row["lexical"]["latency_ms"], 25.0)

    def test_wrong_year_is_withheld_when_the_graph_cannot_change_the_packet(self):
        units = ["Years Ended December 31,\n2024\n2023\nTotal revenue\n612\n511"]
        case = dict(case_id="fixture", group_id="fixture", kind="note",
                    question="What was total revenue for FY2024?", answer="612",
                    anchors={"0": ["total revenue", "612"]})
        policy = dict(lexical_depth=5, evidence_tokens=768, risk_weights={"judgment": 1.0},
                      risk_threshold=0.716, min_hop_terms=2, provider="groq", model="test-model",
                      verify_answer_year=True)
        with patch("graph_fallback_eval.graph_answer_fallback", return_value=([0], "hard_rule", [])) as route:
            answer = {"a": "511", "w": "511", "c": [1]}

            def generate(question, context):
                return answer, json.dumps(answer), 25.0, 100, 20, 0, "test-model"

            row = compare(case, (units, FieldBM25(units), 1.0), policy,
                          lambda text: len(text.split()), generate)
        self.assertFalse(route.call_args.kwargs["answer_usable"])
        self.assertEqual(row["answer_period"]["source_years"], [2023])
        self.assertEqual(row["route_reason"], "answer_year_mismatch")
        self.assertTrue(row["year_withheld"])
        self.assertTrue(row["routed"]["abstained"])
        self.assertEqual(row["routed"]["calls"], 1)
