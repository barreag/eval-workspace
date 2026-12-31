"""Collect development traces for manual error discovery."""
import json
from pathlib import Path
from itertools import groupby
from retrieval import BM25, pages

dev = set(json.loads(Path("splits.json").read_text())["dev"])
rows = [json.loads(line) for line in Path("data/questions.jsonl").read_text().splitlines()]
cases = [row for row in rows if row["financebench_id"] in dev]
assert len(cases) == len(dev)
with open("data/dev.jsonl", "w") as out:
    for doc, group in groupby(sorted(cases, key=lambda x: x["doc_name"]), lambda x: x["doc_name"]):
        texts = pages(Path("data") / (doc + ".pdf"))
        index = BM25(texts)
        for case in group:
            ranking = index.search(case["question"], len(texts))
            gold = sorted({e["evidence_page_num"] for e in case["evidence"]})
            trace = dict(case_id=case["financebench_id"], doc=doc, query=case["question"],
                         gold=gold, ranking=ranking)
            print(json.dumps(trace), file=out, flush=True)
