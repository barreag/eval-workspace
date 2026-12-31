"""Independent checks against the archived page rankings and logits."""
import json
from pathlib import Path
import unittest
from grade import grade


class PassageAudit(unittest.TestCase):
    def test_records(self):
        rows = list(map(json.loads, Path("results/chunks.jsonl").read_text().splitlines()))
        ids = json.loads(Path("splits.json").read_text())["dev"]
        self.assertCountEqual([r["case_id"] for r in rows], ids)
        for r in rows:
            pool = r["candidates"]
            pages = [c["page"] for c in pool]
            self.assertEqual(len(pages), len(set(pages)))
            self.assertLessEqual(len(pages), 10)
            self.assertEqual(r["fusion"]["pages"], pages[:5])
            self.assertEqual([c["rrf"] for c in pool], sorted([c["rrf"] for c in pool], reverse=True))
            reranked = sorted(pool, key=lambda c: -c["logit"])
            self.assertEqual([c["page"] for c in reranked[:5]], r["cross"]["pages"])
            for arm in ("passages", "fusion", "cross"):
                result = r[arm]
                for key, val in grade(result["pages"], r["gold"], r["build"]["pages"]).items():
                    self.assertEqual(result[key], val)
            self.assertGreaterEqual(r["cross"]["ms"], r["fusion"]["ms"])
            self.assertGreaterEqual(r["fusion"]["ms"], r["passages"]["ms"])
