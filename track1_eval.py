"""Track 1 single-variable lexical ablation on FinanceBench dev and blind FinQA transfer."""
from collections import defaultdict
from itertools import groupby
import json
import math
from pathlib import Path
import pickle
from statistics import mean, median
import subprocess
from time import perf_counter, perf_counter_ns

from evaldesign.hillclimb import paired_bootstrap
from evaldesign.spec import load_spec
from fusion import finqa
from grade import grade
from queries import rewrite
from retrieval import BM25
from structured import FieldBM25, search_decomposed, search_dual

ARMS = ("raw", "focus", "dual", "decompose", "structured")


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def git_rev(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def run_arm(arm, bm, field_bm, query):
    if arm == "raw":
        return bm.search(query, 5)
    if arm == "focus":
        return bm.search(rewrite(query, "focus"), 5)
    if arm == "dual":
        return search_dual(bm, query, k=5)
    if arm == "decompose":
        return search_decomposed(bm, query, k=5)
    if arm == "structured":
        return search_decomposed(field_bm, query, k=5)
    raise ValueError(f"Unknown arm: {arm}")


def time_arms(bm, field_bm, query, trials):
    rankings = {}
    times_ms = {}
    for arm in ARMS:
        rankings[arm] = run_arm(arm, bm, field_bm, query)
        samples = []
        for _ in range(trials):
            start = perf_counter_ns()
            run_arm(arm, bm, field_bm, query)
            samples.append((perf_counter_ns() - start) / 1e6)
        times_ms[arm] = median(samples)
    return rankings, times_ms


def summarize_dataset(rows, include_types=False):
    arms_map = {a: {r["case_id"]: r["arms"][a] for r in rows} for a in ARMS}
    metrics = {}
    for arm, cases in arms_map.items():
        assert len(cases) == len(rows)
        times = sorted(c["ms"] for c in cases.values())
        metrics[arm] = {m: mean(c[m] for c in cases.values())
                        for m in ("outcome", "complete", "rr", "ndcg")}
        metrics[arm].update(p50=median(times), p95=times[math.ceil(.95 * len(times)) - 1])

    comparisons = {}
    for baseline in ("raw", "focus"):
        comparisons[baseline] = {}
        for cand in ("dual", "decompose", "structured"):
            boot = paired_bootstrap(arms_map[baseline], arms_map[cand], n_bootstrap=10000, seed=42)
            better = sum(arms_map[cand][cid]["outcome"] > arms_map[baseline][cid]["outcome"]
                         for cid in arms_map[cand])
            tied = sum(arms_map[cand][cid]["outcome"] == arms_map[baseline][cid]["outcome"]
                       for cid in arms_map[cand])
            worse = sum(arms_map[cand][cid]["outcome"] < arms_map[baseline][cid]["outcome"]
                        for cid in arms_map[cand])
            comparisons[baseline][cand] = dict(**boot, better=better, tied=tied, worse=worse)

    seen_builds = {}
    for r in rows:
        key = r.get("doc", r["case_id"])
        if key not in seen_builds:
            seen_builds[key] = r["build"]
    build_totals = {
        key: sum(b[key] for b in seen_builds.values())
        for key in ("bm_s", "bm_bytes", "field_s", "field_bytes")
    }
    build_totals["indexes"] = len(seen_builds)

    out = dict(n_cases=len(rows), n_groups=len({r["group_id"] for r in rows}),
               metrics=metrics, comparisons=comparisons, build=build_totals)
    if include_types:
        by_type = defaultdict(lambda: defaultdict(list))
        for r in rows:
            qt = r["question_type"]
            for arm in ARMS:
                by_type[qt][arm].append(r["arms"][arm]["outcome"])
        out["by_type"] = {
            qt: dict(n=len(vals["raw"]), **{arm: mean(vals[arm]) for arm in ARMS})
            for qt, vals in sorted(by_type.items())
        }
    return out


def eval_dev():
    archived_dev = json.loads(Path("results/dev.json").read_text())["runs"]
    dev_ids = set(json.loads(Path("splits.json").read_text())["dev"])
    cases = [r for r in read_lines("data/questions.jsonl") if r["financebench_id"] in dev_ids]
    assert len(cases) == len(dev_ids) == 62

    rows = []
    with open("results/track1_dev.jsonl", "x") as out:
        for doc, group in groupby(sorted(cases, key=lambda r: r["doc_name"]), lambda r: r["doc_name"]):
            texts = json.loads(Path("data", doc + ".json").read_text())["pages"]
            t0 = perf_counter()
            bm = BM25(texts)
            t1 = perf_counter()
            field_bm = FieldBM25(texts)
            t2 = perf_counter()
            build = dict(
                bm_s=t1 - t0,
                field_s=t2 - t1,
                bm_bytes=len(pickle.dumps(bm, protocol=5)),
                field_bytes=len(pickle.dumps(field_bm, protocol=5)),
            )
            for r in group:
                cid, q = r["financebench_id"], r["question"]
                gold = sorted({e["evidence_page_num"] for e in r["evidence"]})
                size = len(texts)
                rankings, times_ms = time_arms(bm, field_bm, q, trials=11)
                scores = {}
                for arm in ARMS:
                    pages = [p for p, _ in rankings[arm][:5]]
                    scores[arm] = dict(group_id=r["company"], pages=pages, ms=times_ms[arm],
                                       **grade(pages, gold, size))
                for ref_arm in ("raw", "focus"):
                    assert scores[ref_arm]["pages"] == archived_dev[ref_arm][cid]["pages"], (
                        f"Dev replay mismatch for {cid} ({ref_arm})"
                    )
                row = dict(case_id=cid, group_id=r["company"], doc=doc,
                           question_type=r["question_type"], gold=gold, size=size,
                           build=build, arms=scores)
                rows.append(row)
                print(json.dumps(row), file=out, flush=True)
    return rows


def eval_finqa():
    archived_finqa = {r["case_id"]: r["arms"] for r in read_lines("results/finqa.jsonl")}
    rows = []
    with open("results/track1_finqa.jsonl", "x") as out:
        for cid, ticker, units, query, labels in finqa():
            keys, texts = list(units), list(units.values())
            gold = [keys.index(k) for k in labels]
            t0 = perf_counter()
            bm = BM25(texts)
            t1 = perf_counter()
            field_bm = FieldBM25(texts)
            t2 = perf_counter()
            build = dict(
                bm_s=t1 - t0,
                field_s=t2 - t1,
                bm_bytes=len(pickle.dumps(bm, protocol=5)),
                field_bytes=len(pickle.dumps(field_bm, protocol=5)),
            )
            rankings, times_ms = time_arms(bm, field_bm, query, trials=3)
            scores = {}
            for arm in ARMS:
                ids = [i for i, _ in rankings[arm][:5]]
                res = dict(group_id=ticker, pages=[keys[i] for i in ids], ms=times_ms[arm],
                           **grade(ids, gold, len(keys)))
                res["missing"] = [keys[i] for i in res["missing"]]
                scores[arm] = res
            for ref_arm in ("raw", "focus"):
                assert scores[ref_arm]["pages"] == archived_finqa[cid][ref_arm]["pages"], (
                    f"FinQA replay mismatch for {cid} ({ref_arm})"
                )
            row = dict(case_id=cid, group_id=ticker, gold=labels, size=len(keys),
                       build=build, arms=scores)
            rows.append(row)
            print(json.dumps(row), file=out, flush=True)
    assert len(rows) == len(archived_finqa) == 768
    return rows


def main():
    load_spec("contract.json")
    dev_rows = eval_dev()
    finqa_rows = eval_finqa()
    summary = dict(
        retrieval_lab_rev=git_rev("../retrieval-lab"),
        eval_skill_rev=git_rev("../eval-skill"),
        dev=summarize_dataset(dev_rows, include_types=True),
        finqa=summarize_dataset(finqa_rows, include_types=False),
    )
    Path("results/track1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
