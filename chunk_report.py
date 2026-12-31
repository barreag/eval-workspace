"""Summarize page ablations and write company-resampled paired intervals."""
import json
import math
from pathlib import Path
from statistics import mean, median
from evaldesign.hillclimb import paired_bootstrap

ARMS = ["focus", "dense", "passages", "rrf", "fusion", "cross"]


def report():
    prior = {r["case_id"]: r for r in map(json.loads, Path("results/pages.jsonl").read_text().splitlines())}
    rows = list(map(json.loads, Path("results/chunks.jsonl").read_text().splitlines()))
    assert len(rows) == len(prior) == 62 and {r["case_id"] for r in rows} == set(prior)
    builds = {r["doc"]: r["build"] for r in rows}
    totals = {k: sum(v[k] for v in builds.values()) for k in ("pages", "passages", "seconds", "bytes")}
    scores = {arm: {} for arm in ARMS}
    for row in rows:
        cid = row["case_id"]
        old = prior[cid]
        assert set(row["gold"]) == set(old["gold"])
        for arm in ARMS:
            data = old["arms"][arm] if arm in old["arms"] else row[arm]
            scores[arm][cid] = dict(data, group_id=old["group_id"])
    print("# FinanceBench development replay\n")
    print(f"{len(rows)} questions, {len(builds)} filings, {totals['pages']:,} pages, "
          f"{totals['passages']:,} passages. All questions scored.\n")
    print("| Ranking | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    summary = {}
    for arm, by_id in scores.items():
        times = sorted(x["ms"] for x in by_id.values())
        s = {k: mean(v[k] for v in by_id.values()) for k in ("outcome", "complete", "rr", "ndcg")}
        s.update(p50=median(times), p95=times[math.ceil(.95*len(times))-1])
        summary[arm] = s
        print(f"| {arm} | {s['outcome']:.2%} | {s['complete']:.2%} | {s['rr']:.3f} | "
              f"{s['ndcg']:.3f} | {s['p50']:.2f} | {s['p95']:.2f} |")
    print(f"\nPassage indexing took {totals['seconds']:.1f} summed worker-seconds. FAISS indexes "
          f"occupy {totals['bytes']/2**20:.2f} MiB without text or model weights.\n")
    print("| Change | Recall gain (pp) | 95% interval (pp) | Better / tied / worse |")
    print("|---|---:|---:|---:|")
    comparisons = {}
    for a, b in [("dense", "passages"), ("rrf", "fusion"), ("fusion", "cross"), ("rrf", "cross")]:
        comp = paired_bootstrap(scores[a], scores[b], seed=42, n_bootstrap=10000)
        diff = {i: scores[b][i]["outcome"]-v["outcome"] for i, v in scores[a].items()}
        wins = [i for i, d in diff.items() if d > 0]
        losses = [i for i, d in diff.items() if d < 0]
        comparisons[f"{a} to {b}"] = dict(**comp, better=wins, worse=losses)
        lo, hi = comp["ci"]
        print(f"| {a} to {b} | {100*comp['delta']:+.2f} | {100*lo:+.2f} to {100*hi:+.2f} | "
              f"{len(wins)} / {len(rows)-len(wins)-len(losses)} / {len(losses)} |")
    ceiling = mean(len(set(r["gold"]) & {c["page"] for c in r["candidates"]})/len(set(r["gold"])) for r in rows)
    print(f"\nThe top-ten candidate pool contained {ceiling:.2%} of the labeled pages on average. "
          "A reranker cannot recover evidence outside this pool.\n")
    print("See [protocol and interpretation](CHUNKING.md) for stage definitions and caveats.")
    Path("results/chunk_summary.json").write_text(json.dumps(dict(build=totals, metrics=summary,
        comparisons=comparisons, candidate_recall=ceiling), indent=2)+"\n")


if __name__ == "__main__":
    report()
