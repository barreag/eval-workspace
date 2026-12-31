"""Descriptive FinanceBench dev replay. Never read selection or test traces."""
import json
from itertools import groupby
from pathlib import Path
from time import perf_counter

from dense import Dense, Encoder, rrf
from fusion import summarize
from grade import grade
from queries import rewrite
from retrieval import BM25


def run():
    ids = set(json.loads(Path("splits.json").read_text())["dev"])
    companies = {r["financebench_id"]: r["company"] for r in
                 map(json.loads, Path("data/questions.jsonl").read_text().splitlines())}
    cases = list(map(json.loads, Path("data/dev.jsonl").read_text().splitlines()))
    assert len(cases) == len(ids) and {r["case_id"] for r in cases} == ids
    encoder = Encoder()
    output = Path("results/pages.jsonl")
    saved = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    done = {r["case_id"] for r in saved}
    with output.open("a") as f:
        for doc, group in groupby(cases, lambda r: r["doc"]):
            pending = [r for r in group if r["case_id"] not in done]
            if not pending:
                continue
            texts = json.loads(Path("data", doc + ".json").read_text())["pages"]
            bm = BM25(texts)
            dense = Dense(texts, encoder)
            for r in pending:
                cid, q = r["case_id"], r["query"]
                ranks = {}
                start = perf_counter()
                ranks["raw"] = bm.search(q, 20)
                t1 = perf_counter()
                ranks["focus"] = bm.search(rewrite(q, "focus"), 20)
                t2 = perf_counter()
                ranks["dense"] = dense.search(q, 20)
                t3 = perf_counter()
                ranks["rrf"] = rrf(ranks["focus"], ranks["dense"])
                t4 = perf_counter()
                arms = {}
                for a, elapsed in zip(ranks, [t1-start, t2-t1, t3-t2, t4-t1]):
                    pages = [p for p, _ in ranks[a][:5]]
                    arms[a] = dict(group_id=companies[cid], pages=pages, ms=elapsed*1000,
                                   **grade(pages, r["gold"], len(texts)))
                item = dict(case_id=cid, group_id=companies[cid], gold=r["gold"], arms=arms)
                saved.append(item)
                print(json.dumps(item), file=f, flush=True)
    assert len(saved) == len(ids) and {r["case_id"] for r in saved} == ids
    Path("results/page_summary.json").write_text(json.dumps(summarize(saved), indent=2)+"\n")


if __name__ == "__main__":
    run()
