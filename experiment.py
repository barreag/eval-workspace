"""Run from eval-workspace. Each stage reads the preceding frozen decision."""
import json
import math
import pickle
import subprocess
import sys
from itertools import groupby
from pathlib import Path
from statistics import mean, median
from time import perf_counter, perf_counter_ns

from evaldesign.diagnosis import diagnose
from evaldesign.hillclimb import paired_bootstrap
from evaldesign.spec import load_spec
from grade import grade
from queries import rewrite
from retrieval import BM25


def evaluate(index, question, policy):
    start = perf_counter_ns()
    query = rewrite(question, policy)
    ids = [p for p, _ in index.search(query)]
    return ids, (perf_counter_ns() - start) / 1000


def summary(rows):
    labeled = [r for r in rows.values() if r["score"] is not None]
    times = sorted(r["us"] for r in rows.values())
    return dict(coverage=len(labeled)/len(rows), p50=median(times),
                p95=times[math.ceil(.95*len(times))-1],
                **{key: mean(r["score"][key] for r in labeled)
                   for key in ("outcome", "complete", "rr", "ndcg")})


def eligible(a, b):
    return (b["outcome"] > a["outcome"] and b["coverage"] >= a["coverage"]
            and b["complete"] >= a["complete"] and b["p95"] <= 2*a["p95"])


def run(split):
    load_spec("contract.json")
    folder = Path("results")
    path = folder / (split + ".json")
    if path.exists():
        raise SystemExit("Use a fresh output directory for replication")
    policies = ["raw", "expand", "focus", "strip"]
    if split != "dev":
        prior = "dev" if split == "selection" else "selection"
        winner = json.loads((folder / (prior + ".json")).read_text())["advance"]
        if not winner:
            raise SystemExit("No candidate passed the preceding stage")
        policies = ["raw", winner]
    ids = set(json.loads(Path("splits.json").read_text())[split])
    cases = [r for r in map(json.loads, Path("data/questions.jsonl").read_text().splitlines())
             if r["financebench_id"] in ids]
    assert len(cases) == len(ids) == len({r["financebench_id"] for r in cases})
    runs = {p: {} for p in policies}
    builds, probes = {}, []
    for doc, group in groupby(sorted(cases, key=lambda r: r["doc_name"]), lambda r: r["doc_name"]):
        cache = json.loads(Path("data", doc + ".json").read_text())
        start = perf_counter()
        index = BM25(cache["pages"])
        builds[doc] = dict(seconds=perf_counter()-start, parse=cache["parse_seconds"],
                           bytes=len(pickle.dumps(index, protocol=5)))
        for r in group:
            cid, q = r["financebench_id"], r["question"]
            gold = sorted({e["evidence_page_num"] for e in r["evidence"]})
            size = len(index.lengths)
            if cid[-5:] in ("03029", "00807", "01865"):
                def replay(query):
                    return grade(evaluate(index, query, "raw")[0], gold, size)["outcome"]
                probes.append(diagnose(dict(case_id=cid, trace_id=cid, end_to_end=replay(q)),
                    "search", dict(baseline=lambda _: replay(q),
                    check_eval=lambda _: dict(eval_faulty=False, reason="Manually verified physical page"),
                    correct_inputs=lambda _: replay(rewrite(q, "focus")),
                    substitute_correct_output=lambda _: grade(gold, gold, size)["outcome"])))
            for policy in policies:
                pages, _ = evaluate(index, q, policy)
                times = [evaluate(index, q, policy)[1] for _ in range(11)]
                runs[policy][cid] = dict(group_id=r["company"], doc=doc, gold=gold,
                    pages=pages, us=median(times), score=grade(pages, gold, size))
    stats = {p: summary(rows) for p, rows in runs.items()}
    candidates = [p for p in policies[1:] if eligible(stats["raw"], stats[p])]
    advance = max(candidates, key=lambda p: stats[p]["outcome"], default=None)
    comparison = None
    if split != "dev":
        paired = [{i: dict(group_id=r["group_id"], outcome=r["score"]["outcome"])
                   for i, r in rows.items() if r["score"]} for rows in runs.values()]
        comparison = paired_bootstrap(*paired, n_bootstrap=10000, seed=42)
        if comparison["ci"][0] <= 0:
            advance = None
    revision = subprocess.check_output(["git", "-C", "../retrieval-lab", "rev-parse", "HEAD"], text=True).strip()
    result = dict(split=split, revision=revision, stats=stats, comparison=comparison, advance=advance)
    print(json.dumps(result, indent=2))
    path.write_text(json.dumps(dict(**result, builds=builds, probes=probes, runs=runs), indent=2)+"\n")


if __name__ == "__main__":
    run(sys.argv[1])
