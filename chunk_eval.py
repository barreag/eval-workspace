"""Replay the frozen dev questions. Index metadata and vectors are local only."""
import json
from itertools import groupby
from pathlib import Path
from time import perf_counter

import faiss
from cross import CrossEncoder
from dense import Dense, Encoder, rrf
from grade import grade
from passages import candidates, pool
from queries import rewrite
from retrieval import BM25


def evaluate(case, bm, dense, meta, reranker):
    query = case["query"]
    start = perf_counter()
    ranking = dense.search(query, len(meta["parts"]))
    semantic, best = pool(ranking, meta["parents"])
    t1 = perf_counter()
    lexical = bm.search(rewrite(query, "focus"), 20)
    fused = rrf(lexical, semantic[:20], k=10)
    t2 = perf_counter()
    pairs = candidates(fused, best, meta["parts"])
    assert len(pairs) == len(fused)
    reranked = reranker.rerank(query, pairs, k=10)
    t3 = perf_counter()
    result = {}
    for arm, ranks, end in (("passages", semantic, t1), ("fusion", fused, t2),
                            ("cross", reranked, t3)):
        pages = [i for i, _ in ranks[:5]]
        result[arm] = dict(pages=pages, ms=1000*(end-start),
                           **grade(pages, case["gold"], meta["pages"]))
    scores = dict(reranked)
    result["candidates"] = [dict(page=p, passage=best[p], rrf=score, logit=scores[p])
                            for p, score in fused]
    return result


def run():
    ids = set(json.loads(Path("splits.json").read_text())["dev"])
    cases = list(map(json.loads, Path("data/dev.jsonl").read_text().splitlines()))
    assert ids == {r["case_id"] for r in cases} and len(ids) == len(cases)
    root = Path("data/passages")
    encoder, reranker = Encoder(), CrossEncoder()
    output = Path("results/chunks.jsonl")
    if output.exists():
        raise FileExistsError("Archive prior run first")
    for doc, group in groupby(cases, lambda r: r["doc"]):
        path = root / (doc+".json")
        meta = json.loads(path.read_text())
        texts = json.loads(Path("data", doc+".json").read_text())["pages"]
        bm = BM25(texts)
        index = path.with_suffix(".faiss")
        dense = Dense.from_index(faiss.read_index(str(index)), encoder)
        assert dense.index.ntotal == len(meta["parts"]) == len(meta["parents"])
        assert len(texts) == meta["pages"]
        for page, offsets in groupby(range(len(meta["parents"])), meta["parents"].__getitem__):
            assert "".join(meta["parts"][i] for i in offsets) == texts[page]
        assert set(meta["parents"]) == {i for i, t in enumerate(texts) if t.strip()}
        build = dict(seconds=meta["seconds"], bytes=index.stat().st_size,
                     passages=len(meta["parts"]), pages=len(texts))
        for r in group:
            result = evaluate(r, bm, dense, meta, reranker)
            record = dict(case_id=r["case_id"], doc=doc, gold=r["gold"], build=build, **result)
            with output.open("a") as f:
                print(json.dumps(record), file=f)


if __name__ == "__main__":
    run()
