"""Independent audit checks against router evaluation traces and split isolation."""
import json
from pathlib import Path
from statistics import mean
import unittest

from evaldesign import hitl
from grade import grade
from router import T2_AGNOSTIC_WEIGHTS


class RouterEvalAudit(unittest.TestCase):
    def test_router_traces(self):
        summary_path = Path("results/router_summary.json")
        if not summary_path.exists():
            self.skipTest("Router results have not been produced")
        summary = json.loads(summary_path.read_text())
        t1_dev = {
            r["case_id"]: r["arms"]["structured"]
            for r in map(json.loads, Path("results/track1_dev.jsonl").read_text().splitlines())
        }
        t1_fq = {
            r["case_id"]: r["arms"]["structured"]
            for r in map(json.loads, Path("results/track1_finqa.jsonl").read_text().splitlines())
        }
        t2_fq = {
            r["case_id"]: r["arms"]["hybrid_bge"]
            for r in map(json.loads, Path("results/track2_finqa.jsonl").read_text().splitlines())
        }

        offline_keys = {"gold", "expected", "label", "is_error", "reference", "answer_key"}

        for name, expected, ref in (("dev", 62, t1_dev), ("finqa", 768, t1_fq)):
            rows = list(map(json.loads, Path(f"results/router_{name}.jsonl").read_text().splitlines()))
            self.assertEqual(len(rows), expected)
            self.assertEqual(len({r["case_id"] for r in rows}), expected)
            self.assertEqual(summary[name]["n_cases"], expected)

            for r in rows:
                cid = r["case_id"]
                self.assertEqual(r["arms"]["structured"]["pages"], ref[cid]["pages"])
                self.assertFalse(set(r["signals"]) & offline_keys)
                for val in r["signals"].values():
                    self.assertGreaterEqual(val, 0.0)
                    self.assertLessEqual(val, 1.0)
                if name == "dev":
                    for arm in ("structured", "slot"):
                        res = r["arms"][arm]
                        exp = grade(res["pages"], r["gold"], r["size"])
                        for key, val in exp.items():
                            self.assertEqual(res[key], val)
                else:
                    gold_set = set(r["gold"])
                    for arm in ("structured", "slot"):
                        res = r["arms"][arm]
                        pages = res["pages"]
                        self.assertLessEqual(len(pages), 5)
                        self.assertEqual(len(pages), len(set(pages)))
                        self.assertEqual(set(res["missing"]), gold_set - set(pages))
                        self.assertAlmostEqual(res["outcome"], len(gold_set & set(pages)) / len(gold_set))

            for arm in ("structured", "slot"):
                for m in ("outcome", "complete", "rr", "ndcg"):
                    self.assertAlmostEqual(
                        summary[name]["metrics"][arm][m],
                        mean(r["arms"][arm][m] for r in rows),
                    )

        # Verify zero company overlap in FinQA router fit vs blind test split via hitl.report!
        fq_rows = list(map(json.loads, Path("results/router_finqa.jsonl").read_text().splitlines()))
        fit_cos = set(summary["finqa"]["fit_companies"])
        test_cos = set(summary["finqa"]["test_companies"])
        self.assertEqual(len(fit_cos), 44)
        self.assertEqual(len(test_cos), 44)
        self.assertFalse(fit_cos & test_cos)
        fit_b = [
            dict(case_id=r["case_id"], group_id=r["group_id"],
                 risk=hitl.runtime_risk({k: r["signals"][k] for k in T2_AGNOSTIC_WEIGHTS}, T2_AGNOSTIC_WEIGHTS),
                 is_error=bool(t2_fq[r["case_id"]]["complete"] < 1), hard_rule=False)
            for r in fq_rows if r["group_id"] in fit_cos
        ]
        test_b = [
            dict(case_id=r["case_id"], group_id=r["group_id"],
                 risk=hitl.runtime_risk({k: r["signals"][k] for k in T2_AGNOSTIC_WEIGHTS}, T2_AGNOSTIC_WEIGHTS),
                 is_error=bool(t2_fq[r["case_id"]]["complete"] < 1), hard_rule=False)
            for r in fq_rows if r["group_id"] in test_cos
        ]
        fitted = hitl.fit(fit_b, policy_version="audit-v1", max_escaped_error=None,
                          capacity=0.20, strategy="min_cost", review_cost=1.0, error_cost=6.0)
        rep = hitl.report(fitted, test_b)
        self.assertAlmostEqual(rep["metrics"]["review_load"],
                               summary["finqa"]["gate_b"][0]["report"]["metrics"]["review_load"])


if __name__ == "__main__":
    unittest.main()
