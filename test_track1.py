"""Independent audit checks against archived Track 1 dev and FinQA traces."""
import json
from pathlib import Path
from statistics import mean
import unittest

from grade import grade

ARMS = ("raw", "focus", "dual", "decompose", "structured")


class Track1Audit(unittest.TestCase):
    def test_track1_traces(self):
        summary_path = Path("results/track1_summary.json")
        if not summary_path.exists():
            self.skipTest("Track 1 results have not been produced")
        summary = json.loads(summary_path.read_text())
        archived_dev = json.loads(Path("results/dev.json").read_text())["runs"]
        archived_finqa = {
            r["case_id"]: r["arms"]
            for r in map(json.loads, Path("results/finqa.jsonl").read_text().splitlines())
        }

        for name, expected in (("dev", 62), ("finqa", 768)):
            rows = list(map(json.loads, Path(f"results/track1_{name}.jsonl").read_text().splitlines()))
            self.assertEqual(len(rows), expected)
            self.assertEqual(len({r["case_id"] for r in rows}), expected)
            self.assertEqual(summary[name]["n_cases"], expected)

            for r in rows:
                cid = r["case_id"]
                if name == "dev":
                    for ref in ("raw", "focus"):
                        self.assertEqual(r["arms"][ref]["pages"], archived_dev[ref][cid]["pages"])
                    gold_ids = r["gold"]
                    for arm in ARMS:
                        res = r["arms"][arm]
                        exp = grade(res["pages"], gold_ids, r["size"])
                        for key, val in exp.items():
                            self.assertEqual(res[key], val)
                else:
                    for ref in ("raw", "focus"):
                        self.assertEqual(r["arms"][ref]["pages"], archived_finqa[cid][ref]["pages"])
                    self.assertEqual(len(r["arms"]["raw"]["pages"]), min(5, len(r["arms"]["raw"]["pages"])))
                    gold_set = set(r["gold"])
                    for arm in ARMS:
                        res = r["arms"][arm]
                        pages = res["pages"]
                        self.assertLessEqual(len(pages), 5)
                        self.assertEqual(len(pages), len(set(pages)))
                        self.assertEqual(set(res["missing"]), gold_set - set(pages))
                        self.assertAlmostEqual(res["outcome"], len(gold_set & set(pages)) / len(gold_set))
                        self.assertEqual(res["complete"], int(gold_set.issubset(pages)))

            for arm in ARMS:
                for m in ("outcome", "complete", "rr", "ndcg"):
                    self.assertAlmostEqual(
                        summary[name]["metrics"][arm][m],
                        mean(r["arms"][arm][m] for r in rows),
                    )


if __name__ == "__main__":
    unittest.main()
