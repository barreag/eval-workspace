"""Independent audit checks against Track 2 dev and FinQA traces."""
import json
from pathlib import Path
from statistics import mean
import unittest

from grade import grade

DEV_ARMS = ("structured", "hybrid_minilm", "bge_ctx_top15", "hybrid_bge")
FINQA_ARMS = ("structured", "bge_dense", "hybrid_bge")


class Track2Audit(unittest.TestCase):
    def test_track2_traces(self):
        summary_path = Path("results/track2_summary.json")
        if not summary_path.exists():
            self.skipTest("Track 2 results have not been produced")
        summary = json.loads(summary_path.read_text())
        t1_dev = {
            r["case_id"]: r["arms"]["structured"]
            for r in map(json.loads, Path("results/track1_dev.jsonl").read_text().splitlines())
        }
        t1_fq = {
            r["case_id"]: r["arms"]["structured"]
            for r in map(json.loads, Path("results/track1_finqa.jsonl").read_text().splitlines())
        }

        for name, expected, arms, ref in (
            ("dev", 62, DEV_ARMS, t1_dev),
            ("finqa", 768, FINQA_ARMS, t1_fq),
        ):
            rows = list(map(json.loads, Path(f"results/track2_{name}.jsonl").read_text().splitlines()))
            self.assertEqual(len(rows), expected)
            self.assertEqual(len({r["case_id"] for r in rows}), expected)
            self.assertEqual(summary[name]["n_cases"], expected)

            for r in rows:
                cid = r["case_id"]
                self.assertEqual(r["arms"]["structured"]["pages"], ref[cid]["pages"])
                if name == "dev":
                    for arm in arms:
                        res = r["arms"][arm]
                        exp = grade(res["pages"], r["gold"], r["size"])
                        for key, val in exp.items():
                            self.assertEqual(res[key], val)
                else:
                    gold_set = set(r["gold"])
                    for arm in arms:
                        res = r["arms"][arm]
                        pages = res["pages"]
                        self.assertLessEqual(len(pages), 5)
                        self.assertEqual(len(pages), len(set(pages)))
                        self.assertEqual(set(res["missing"]), gold_set - set(pages))
                        self.assertAlmostEqual(res["outcome"], len(gold_set & set(pages)) / len(gold_set))
                        self.assertEqual(res["complete"], int(gold_set.issubset(pages)))

            for arm in arms:
                for m in ("outcome", "complete", "rr", "ndcg"):
                    self.assertAlmostEqual(
                        summary[name]["metrics"][arm][m],
                        mean(r["arms"][arm][m] for r in rows),
                    )


if __name__ == "__main__":
    unittest.main()
