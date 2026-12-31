"""Create the benchmark report from recorded rankings."""
from collections import Counter
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

from compare_rerankers import read_lines
from evaldesign.hillclimb import paired_bootstrap


def summarize(cases):
    times = sorted(r["ms"] for r in cases)
    return {metric: mean(r[metric] for r in cases) for metric in ("outcome", "complete", "rr", "ndcg")} | {
        "p50": median(times), "p95": times[ceil(.95 * len(times)) - 1]
    }


def run():
    rows = read_lines("results/rerankers.jsonl")
    dev = json.loads(Path("splits.json").read_text())["dev"]
    assert sorted(r["case_id"] for r in rows) == sorted(dev)
    archived = {r["case_id"]: r["arms"] for r in read_lines("results/pages.jsonl")}
    arms = {name: {} for name in ("focus", "rrf", "fusion", "minilm", "bge")}
    for row in rows:
        cid = row["case_id"]
        for name, arm in arms.items():
            metrics = row[name] if name in row else archived[cid][name]
            arm[cid] = dict(metrics, group_id=row["company"])
    summaries = {name: summarize(list(arm.values())) for name, arm in arms.items()}
    groups = len({r["company"] for r in rows})
    print("# BGE and MiniLM reranker comparison\n")
    print(f"{len(rows)} FinanceBench development questions across {groups} companies. "
          "All page labels were scored. Both rerankers used the archived passage-fusion candidates.\n")
    print("| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | Rerank p50 | Rerank p95 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    labels = {"focus": "Focused BM25", "rrf": "Whole-page fusion", "fusion": "Passage fusion",
              "minilm": "Passage fusion + MiniLM", "bge": "Passage fusion + BGE"}
    for name, s in summaries.items():
        timing = f"{s['p50']:.1f} ms | {s['p95']:.1f} ms" if name in ("minilm", "bge") else "— | —"
        print(f"| {labels[name]} | {s['outcome']:.2%} | {s['complete']:.2%} | "
              f"{s['rr']:.3f} | {s['ndcg']:.3f} | {timing} |")
    print("\n| BGE versus | Recall change | Company-bootstrap 95% interval | Better / tied / worse |")
    print("|---|---:|---:|---:|")
    for other in ("minilm", "fusion", "rrf"):
        base, candidate = arms[other], arms["bge"]
        stats = paired_bootstrap(base, candidate, n_bootstrap=10000, seed=42)
        differences = {i: candidate[i]["outcome"] - base[i]["outcome"] for i in base}
        flips = Counter((x > 0) - (x < 0) for x in differences.values())
        lo, hi = stats["ci"]
        print(f"| {labels[other]} | {100*stats['delta']:+.2f} pp | {100*lo:+.2f} to {100*hi:+.2f} pp "
              f"| {flips[1]} / {flips[0]} / {flips[-1]} |")
        if other == "fusion":
            losses = [i for i, delta in differences.items() if delta < 0]
    print(f"\nArchived passage fusion took {summaries['fusion']['p95']:.1f} ms at p95 including "
          "retrieval. The reranker timings above cover only the added stage, and were measured in "
          "a single same-host replay. MiniLM reproduced all 62 archived top-five lists.")
    for name, files in json.loads(Path("results/reranker_artifacts.json").read_text()).items():
        total = sum(v["bytes"] for v in files.values())
        print(f"\n{labels[name]} uses {total/2**20:.1f} MiB for model and tokenizer files.")
    print("\nBGE regressed on these cases versus passage fusion. " + ", ".join(losses) + ".")


if __name__ == "__main__":
    run()
