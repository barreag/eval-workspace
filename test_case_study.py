"""Cheap grader, provider, and archived-trace checks that never call paid APIs."""
import json
from pathlib import Path
import unittest

from answer_cases import FINBENCH_TICKERS, read_lines
from answer_v2 import PROTOCOL
from case_study_cases import DIAGNOSTIC_IDS
from case_study_eval import GROQ_MODEL, LOCAL_MODEL, dollar_estimate, extract, request_body, score


class CaseStudyChecks(unittest.TestCase):
    def test_citations_cover_each_source_operand(self):
        case = {"answer": "25%", "anchors": {"1": ["Sales 20"], "2": ["Profit 5"]}}
        packet = [{"id": 1, "page": 1, "text": "Sales 20"}, {"id": 2, "page": 2, "text": "Profit 5"}]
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
        response = {"output": [{"type": "reasoning"},
                               {"type": "message", "content": [{"type": "output_text", "text": "sample"}]}],
                    "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 500},
                              "output_tokens": 100}}
        self.assertEqual(extract("openai", response), ("sample", 1000, 100, 500))
        self.assertAlmostEqual(dollar_estimate("openai", 1000, 100, 500), 0.0008625)

    def test_diagnostic_archives(self):
        expected_keys = {(cid, cond) for cid in DIAGNOSTIC_IDS for cond in ("gold", "retrieved", "packed")}
        hashes = {}
        for provider, model in (("local", LOCAL_MODEL), ("groq", GROQ_MODEL)):
            rows = read_lines(f"results/case_study_diagnostic_{provider}.jsonl")
            self.assertEqual(len(rows), 9)
            keys = {(r["case_id"], r["condition"]) for r in rows}
            self.assertEqual(keys, expected_keys)
            provider_hashes = {}
            for r in rows:
                self.assertEqual(r["model"], model)
                self.assertFalse(r["served_model"].startswith("/"))
                self.assertRegex(r["input_sha256"], r"^[a-f0-9]{64}$")
                self.assertEqual(r["outcome"], int(r["numeric_correct"] and r["supported"]))
                expected_usd = dollar_estimate(provider, r["input_tokens"], r["output_tokens"], r["cached_tokens"])
                self.assertAlmostEqual(r["list_price_usd"], expected_usd, places=12)
                provider_hashes[(r["case_id"], r["condition"])] = r["input_sha256"]
            hashes[provider] = provider_hashes
        self.assertEqual(hashes["local"], hashes["groq"])

    def test_heldout_archives(self):
        manifest = json.loads(Path("finrank_holdout.json").read_text())
        fresh_groups = {r["group_id"] for r in read_lines("results/answer_fresh.jsonl")}
        issuers = {meta["ticker"] for meta in manifest.values()}
        self.assertEqual(len(manifest), 8)
        self.assertEqual(len(issuers), 8)
        self.assertFalse(issuers & FINBENCH_TICKERS)
        self.assertFalse(issuers & fresh_groups)

        expected_keys = {(cid, cond) for cid in manifest for cond in ("legacy", "packed")}
        hashes = {}
        for provider, model in (("local", LOCAL_MODEL), ("groq", GROQ_MODEL)):
            rows = read_lines(f"results/case_study_heldout_{provider}.jsonl")
            self.assertEqual(len(rows), 16)
            keys = {(r["case_id"], r["condition"]) for r in rows}
            self.assertEqual(keys, expected_keys)
            provider_hashes = {}
            for r in rows:
                self.assertEqual(r["model"], model)
                self.assertEqual(r["group_id"], manifest[r["case_id"]]["ticker"])
                self.assertFalse(r["served_model"].startswith("/"))
                self.assertRegex(r["input_sha256"], r"^[a-f0-9]{64}$")
                self.assertEqual(r["outcome"], int(r["numeric_correct"] and r["supported"]))
                expected_usd = dollar_estimate(provider, r["input_tokens"], r["output_tokens"], r["cached_tokens"])
                self.assertAlmostEqual(r["list_price_usd"], expected_usd, places=12)
                provider_hashes[(r["case_id"], r["condition"])] = r["input_sha256"]
            hashes[provider] = provider_hashes
        self.assertEqual(hashes["local"], hashes["groq"])

    def test_hosted_answer_v2_archives(self):
        for name, expected_count in (("dev", 7), ("fresh", 20)):
            base = {r["case_id"]: r for r in read_lines(f"results/answer_{name}.jsonl")}
            local_v2 = {r["case_id"]: r for r in read_lines(f"results/answer_v2_{name}.jsonl")}
            groq_v2 = read_lines(f"results/answer_v2_{name}_groq.jsonl")
            self.assertEqual(len(groq_v2), expected_count)
            self.assertCountEqual([r["case_id"] for r in groq_v2], list(base))
            for r in groq_v2:
                b = base[r["case_id"]]
                lv = local_v2[r["case_id"]]
                self.assertEqual(r["protocol"], PROTOCOL)
                self.assertEqual(r["model"], GROQ_MODEL)
                self.assertEqual(r["provider"], "groq")
                self.assertFalse(r["served_model"].startswith("/"))
                self.assertEqual(r["target"], b["target"])
                self.assertEqual(r["route"], b["route"])
                self.assertEqual("control" in r, "control" in b)
                for k in ("5", "15"):
                    arm = r[k]
                    self.assertEqual(arm["candidate_units"], b[k]["candidate_units"])
                    self.assertEqual(arm["context_sha256"], lv[k]["context_sha256"])
                    self.assertLessEqual(arm["evidence_tokens"], 768)
                    self.assertEqual(arm["outcome"], int(arm["numeric_correct"] and arm["supported"]))
                    expected_usd = dollar_estimate("groq", arm["input_tokens"], arm["output_tokens"], arm["cached_tokens"])
                    self.assertAlmostEqual(arm["list_price_usd"], expected_usd, places=12)
                if "control" in r:
                    ctrl = r["control"]
                    self.assertEqual(ctrl["evidence_tokens"], 0)
                    self.assertEqual(ctrl["candidate_units"], [])
                    expected_usd = dollar_estimate("groq", ctrl["input_tokens"], ctrl["output_tokens"], ctrl["cached_tokens"])
                    self.assertAlmostEqual(ctrl["list_price_usd"], expected_usd, places=12)
