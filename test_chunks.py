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

    def test_passage_diagnosis(self):
        original = {r["case_id"]: r for r in map(json.loads, Path("results/chunks.jsonl").read_text().splitlines())}
        audits = list(map(json.loads, Path("results/passage_diagnosis.jsonl").read_text().splitlines()))
        self.assertCountEqual([r["case_id"] for r in audits], list(original))
        for audit in audits:
            row = original[audit["case_id"]]
            self.assertEqual(audit["gold"], row["gold"])
            self.assertEqual(audit["previously_regressed"], row["cross"]["outcome"] < row["fusion"]["outcome"])
            if not audit["manual"]:
                continue
            self.assertEqual(audit["baseline"]["pages"], row["cross"]["pages"])
            candidate_pages = {c["page"] for c in row["candidates"]}
            base_logits = dict(audit["independent"]["baseline"]["ranking"])
            for arm in ("baseline", "existing", "span_probe"):
                for replay in (audit[arm], audit["independent"][arm]):
                    self.assertEqual({p for p, _ in replay["ranking"]}, candidate_pages)
                    expected = grade(replay["pages"], row["gold"], row["build"]["pages"])
                    self.assertEqual(replay["outcome"], expected["outcome"])
                changed = set(audit.get(
                    "span_changed_pages" if arm == "span_probe" else arm + "_changed_pages", []))
                self.assertTrue(changed <= candidate_pages.intersection(row["gold"]))
                for page, logit in audit["independent"][arm]["ranking"]:
                    if page not in changed:
                        self.assertEqual(logit, base_logits[page])

    def test_reranker_comparison(self):
        original = {r["case_id"]: r for r in map(json.loads, Path("results/chunks.jsonl").read_text().splitlines())}
        replay = list(map(json.loads, Path("results/rerankers.jsonl").read_text().splitlines()))
        self.assertCountEqual([r["case_id"] for r in replay], list(original))
        for row in replay:
            archived = original[row["case_id"]]
            self.assertEqual(row["minilm"]["pages"], archived["cross"]["pages"])
            self.assertEqual(row["fusion"], archived["fusion"])
            self.assertEqual(row["gold"], archived["gold"])
            candidates = [c["page"] for c in archived["candidates"]]
            for arm in ("minilm", "bge"):
                rank = row[arm]["ranking"]
                self.assertCountEqual([p for p, _ in rank], candidates)
                rank_by_score = sorted(rank, key=lambda pair: (-pair[1], candidates.index(pair[0])))
                self.assertEqual([p for p, _ in rank_by_score[:5]], row[arm]["pages"])
                expect = grade(row[arm]["pages"], row["gold"], archived["build"]["pages"])
                for metric, value in expect.items():
                    self.assertEqual(row[arm][metric], value)
