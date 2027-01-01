"""Bare-stdlib offline CI audit checks for Track 4 graph fusion and lazy packing archives."""
import json
from pathlib import Path
import unittest

from answer_cases import read_lines
from grade import grade


class Track4Audit(unittest.TestCase):
    def test_track4_dev_and_baseline_parity(self):
        router_dev = {r["case_id"]: r for r in read_lines("results/router_dev.jsonl")}
        rows = read_lines("results/track4_dev.jsonl")
        self.assertEqual(len(rows), 62)
        self.assertCountEqual([r["case_id"] for r in rows], list(router_dev))
        for r in rows:
            cid = r["case_id"]
            self.assertEqual(r["arms"]["B0"]["pages"], router_dev[cid]["arms"]["slot"]["pages"])
            gold = r["gold"]
            size = r["size"]
            for arm in r["arms"]:
                payload = r["arms"][arm]
                exp = grade(payload["pages"], gold, size)
                for k, v in exp.items():
                    self.assertEqual(payload[k], v)
                self.assertLessEqual(payload["packed_tokens"], 768)
                self.assertIn(payload["packed_complete"], (0, 1))
            self.assertEqual(r["arms"]["G_note"]["slot_pages"], r["arms"]["B0"]["pages"])

    def test_track4_pack_archive(self):
        pack_rows = read_lines("results/track4_pack.jsonl")
        self.assertGreaterEqual(len(pack_rows), 1)
        for r in pack_rows:
            for arm in ("B0", "G_note", "L_docling_B0", "L_docling_G_note"):
                payload = r["arms"][arm]
                exp = grade(payload["pages"], r["gold"], r["size"])
                for k, v in exp.items():
                    self.assertEqual(payload[k], v)
                self.assertLessEqual(payload["packed_tokens"], 768)
                self.assertIn(payload["packed_complete"], (0, 1))

    def test_track4_lazy_docling_stats(self):
        path = Path("results/track4_lazy_docling.json")
        if not path.exists():
            self.skipTest("Lazy Docling timing archive missing")
        stats = json.loads(path.read_text())
        self.assertEqual(stats["doc"], "ULTABEAUTY_2023Q4_EARNINGS")
        self.assertEqual(stats["lazy_pages"], 5)
        self.assertTrue(stats["unselected_unchanged"])
        self.assertGreater(stats["elapsed_s"], 0)


if __name__ == "__main__":
    unittest.main()
