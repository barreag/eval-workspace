"""Audit archived rankings without rerunning any model."""
import json
import unittest
from pathlib import Path
from statistics import mean
from math import log2


class TraceAudit(unittest.TestCase):
    def test_archives(self):
        for name, report, expected in [("finqa", "summary", 768), ("pages", "page_summary", 62)]:
            path = Path(f"results/{report}.json")
            if not path.exists():
                self.skipTest("Results have not been produced")
            summary = json.loads(path.read_text())
            rows = list(map(json.loads, Path(f"results/{name}.jsonl").read_text().splitlines()))
            self.assertEqual(len(rows), expected)
            self.assertEqual(len({r["case_id"] for r in rows}), expected)
            if name == "pages":
                old = json.loads(Path("results/dev.json").read_text())["runs"]
                for row in rows:
                    for arm in ["raw", "focus"]:
                        self.assertEqual(row["arms"][arm]["pages"], old[arm][row["case_id"]]["pages"])
            for arm in ["raw", "focus", "dense", "rrf"]:
                for r in rows:
                    result = r["arms"][arm]
                    ranked, gold = result["pages"], set(r["gold"])
                    self.assertTrue(gold)
                    self.assertLessEqual(len(ranked), 5)
                    self.assertEqual(len(ranked), len(set(ranked)))
                    self.assertEqual(set(result["missing"]), gold - set(ranked))
                    self.assertEqual(result["outcome"], len(gold.intersection(ranked))/len(gold))
                    self.assertEqual(result["complete"], gold.issubset(ranked))
                    ranks = [ranked.index(p)+1 for p in gold.intersection(ranked)]
                    self.assertEqual(result["rr"], 1/min(ranks) if ranks else 0)
                    dcg = sum(1/log2(x+1) for x in ranks)
                    ideal = sum(1/log2(x+2) for x in range(min(len(gold), 5)))
                    self.assertAlmostEqual(result["ndcg"], dcg/ideal)
                for m in ["outcome", "complete", "rr", "ndcg"]:
                    self.assertAlmostEqual(summary[arm][m], mean(r["arms"][arm][m] for r in rows))
