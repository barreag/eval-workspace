"""Bare-stdlib offline CI audit checks for Track 3 parsing, PageIndex, Docling, and answer traces."""
import json
from pathlib import Path
import unittest

from answer_cases import read_lines
from case_study_eval import GROQ_MODEL, dollar_estimate
from grade import grade
from track3_eval import GROQ_NAV_MODEL, nav_usd


class Track3Audit(unittest.TestCase):
    def test_track3_dev_and_baseline_parity(self):
        router_dev = {r["case_id"]: r for r in read_lines("results/router_dev.jsonl")}
        rows = read_lines("results/track3_dev.jsonl")
        self.assertEqual(len(rows), 62)
        self.assertCountEqual([r["case_id"] for r in rows], list(router_dev))
        for r in rows:
            cid = r["case_id"]
            self.assertEqual(r["arms"]["B0"]["pages"], router_dev[cid]["arms"]["slot"]["pages"])
            gold = r["gold"]
            size = r["size"]
            cand = set(r["candidate_pages_t1"])
            self.assertEqual(r["tree_hit_t1"], int(set(gold).issubset(cand)))
            for arm in ("B0", "P1", "T1_raw_hybrid", "T1_strict", "T1_hybrid"):
                exp = grade(r["arms"][arm]["pages"], gold, size)
                for k, v in exp.items():
                    self.assertEqual(r["arms"][arm][k], v)

    def test_track3_llm_dev_archive(self):
        dev = {r["case_id"]: r for r in read_lines("results/track3_dev.jsonl")}
        rows = read_lines("results/track3_llm_dev.jsonl")
        self.assertEqual(len(rows), 62)
        self.assertCountEqual([r["case_id"] for r in rows], list(dev))
        for r in rows:
            self.assertEqual(r["model"], GROQ_NAV_MODEL)
            self.assertFalse(r["served_model"].startswith("/"))
            self.assertAlmostEqual(
                r["list_price_usd"],
                nav_usd(r["input_tokens"], r["output_tokens"], r["cached_tokens"]),
                places=12,
            )
            cand = set(r["candidate_pages"])
            self.assertEqual(r["tree_hit"], int(set(r["gold"]).issubset(cand)))
            for arm in ("T2_strict", "T2_hybrid", "T2_soft_P1", "T2_soft_B0", "T2_router_B0"):
                exp = grade(r["arms"][arm]["pages"], r["gold"], r["size"])
                for k, v in exp.items():
                    self.assertEqual(r["arms"][arm][k], v)

    def test_track3_docling_archive(self):
        rows = read_lines("results/track3_docling.jsonl")
        self.assertGreaterEqual(len(rows), 1)
        for r in rows:
            for arm in ("B0", "P1", "P2", "T1_docling_hybrid"):
                a = r["arms"][arm]
                exp = grade(a["pages"], r["gold"], r["size"])
                for k, v in exp.items():
                    self.assertEqual(a[k], v)
                self.assertLessEqual(a["packed_tokens"], 768)
                self.assertIn(a["packed_complete"], (0, 1))

    def test_track3_answer_archive(self):
        base = {r["case_id"]: r for r in read_lines("results/answer_v2_dev_groq.jsonl")}
        rows = read_lines("results/track3_answer_dev_groq.jsonl")
        self.assertEqual(len(rows), 7)
        self.assertCountEqual([r["case_id"] for r in rows], list(base))
        for r in rows:
            self.assertEqual(r["model"], GROQ_MODEL)
            self.assertFalse(r["served_model"].startswith("/"))
            self.assertRegex(r["context_sha256"], r"^[a-f0-9]{64}$")
            self.assertLessEqual(r["evidence_tokens"], 768)
            self.assertEqual(r["target"], base[r["case_id"]]["target"])
            self.assertEqual(r["outcome"], int(r["numeric_correct"] and r["supported"]))
            self.assertAlmostEqual(
                r["list_price_usd"],
                dollar_estimate("groq", r["input_tokens"], r["output_tokens"], r["cached_tokens"]),
                places=12,
            )


if __name__ == "__main__":
    unittest.main()
