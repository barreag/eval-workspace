"""Fixed evaluation on new issuers. No rank parameter search."""
import hashlib
import json
import math
import pickle
import statistics
from pathlib import Path
from time import perf_counter

import faiss
from dense import Encoder, Dense, rrf
from evaldesign.hillclimb import paired_bootstrap
from grade import grade
from queries import rewrite
from retrieval import BM25

EXCLUDED = set("ADBE AES AWK GIS JPM KHC LMT MMM NKE".split())
ARMS = ("raw", "focus", "dense", "rrf")


def finqa():
    source = Path("data/finqa.json").read_bytes()
    if hashlib.sha256(source).hexdigest() != "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51":
        raise ValueError("FinQA checksum mismatch")
    for r in json.loads(source):
        ticker = r["id"].split("/")[0]
        if ticker in EXCLUDED:
            continue
        units = {f"text_{i}": t for i, t in enumerate(r["pre_text"] + r["post_text"])}
        header = r["table"][0]
        units["table_0"] = " | ".join(header)
        for i, row in enumerate(r["table"][1:], 1):
            units[f"table_{i}"] = " | ".join(f"{h}: {v}" for h, v in zip(header, row, strict=True))
        yield r["id"], ticker, units, r["qa"]["question"], list(r["qa"]["gold_inds"])


def replay():
    for r in map(json.loads, Path("data/dev.jsonl").read_text().splitlines()):
        if r["case_id"][-5:] in ("03029", "00807", "01865"):
            texts = json.loads(Path("data", r["doc"]+".json").read_text())["pages"]
            yield r["case_id"], "MMM", dict(enumerate(texts)), r["query"], r["gold"]


def bench(case, encoder):
    cid, group, units, query, labels = case
    keys, texts = list(units), list(units.values())
    gold = [keys.index(k) for k in labels]
    start = perf_counter()
    bm = BM25(texts)
    mid = perf_counter()
    dense = Dense(texts, encoder)
    end = perf_counter()
    build = dict(bm_s=mid-start, dense_s=end-mid, bm_bytes=len(pickle.dumps(bm, protocol=5)),
                 dense_bytes=faiss.serialize_index(dense.index).nbytes)
    times = {a: [] for a in ARMS}
    for _ in range(4):
        ranks = {}
        start = perf_counter()
        ranks["raw"] = bm.search(query, 20)
        t1 = perf_counter()
        ranks["focus"] = bm.search(rewrite(query, "focus"), 20)
        t2 = perf_counter()
        ranks["dense"] = dense.search(query, 20)
        t3 = perf_counter()
        ranks["rrf"] = rrf(ranks["focus"], ranks["dense"])
        t4 = perf_counter()
        for a, duration in zip(ARMS, (t1-start, t2-t1, t3-t2, t4-t1)):
            times[a].append(duration*1000)
    scores = {}
    for a in ARMS:
        ids = [i for i, _ in ranks[a][:5]]
        scores[a] = dict(group_id=group, pages=[keys[i] for i in ids],
                         ms=statistics.median(times[a][1:]), **grade(ids, gold, len(keys)))
        scores[a]["missing"] = [keys[i] for i in scores[a]["missing"]]
    return dict(case_id=cid, group_id=group, gold=labels, size=len(keys), build=build, arms=scores)


def summarize(rows):
    arms = {a: {r["case_id"]: r["arms"][a] for r in rows} for a in ARMS}
    out = {}
    for a, cases in arms.items():
        assert len(cases) == len(rows)
        times = sorted(c["ms"] for c in cases.values())
        out[a] = {m: statistics.mean(c[m] for c in cases.values())
                  for m in ("outcome", "complete", "rr", "ndcg")}
        out[a].update(p50=statistics.median(times), p95=times[math.ceil(.95*len(times))-1])
    out["comparisons"] = {a: paired_bootstrap(arms["focus"], arms[a], n_bootstrap=10000, seed=42)
                          for a in ("raw", "dense", "rrf")}
    return out


if __name__ == "__main__":
    encoder = Encoder()
    for name, cases in [("replay", replay()), ("finqa", finqa())]:
        rows = []
        with open(f"results/{name}.jsonl", "x") as f:
            for case in cases:
                rows.append(bench(case, encoder))
                print(json.dumps(rows[-1]), file=f, flush=True)
        if name == "finqa":
            Path("results/summary.json").write_text(json.dumps(summarize(rows), indent=2)+"\n")
