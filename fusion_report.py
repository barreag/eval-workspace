"""Regenerate public tables from the archived outputs."""
import json
from pathlib import Path
from collections import defaultdict


def report(name, archive, summary):
    rows = list(map(json.loads, Path(f"results/{archive}.jsonl").read_text().splitlines()))
    stats = json.loads(Path(f"results/{summary}.json").read_text())
    diff = defaultdict(list)
    for row in rows:
        arms = row["arms"]
        diff[row["group_id"]].append(arms["rrf"]["outcome"]-arms["focus"]["outcome"])
    print(f"## {name}\n\n{len(rows)} queries from {len(diff)} companies.\n")
    print("| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for a in ["raw", "focus", "dense", "rrf"]:
        s = stats[a]
        print(f"| {a} | {s['outcome']:.2%} | {s['complete']:.2%} | {s['rr']:.3f} | {s['ndcg']:.3f} | {s['p50']:.3f} | {s['p95']:.3f} |")
    delta = stats["comparisons"]["rrf"]
    print(f"\nRRF minus focus was {100*delta['delta']:+.2f} percentage points "
          f"(95% company bootstrap interval {100*delta['ci'][0]:+.2f} to {100*delta['ci'][1]:+.2f}).")
    changes = [x for group in diff.values() for x in group]
    print(f"Fusion helped {sum(x>0 for x in changes)}, tied {changes.count(0)} and hurt "
          f"{sum(x<0 for x in changes)} queries.\n")
    if archive == "finqa":
        for a in ["bm", "dense"]:
            seconds = sum(r["build"][a+"_s"] for r in rows)
            size = sum(r["build"][a+"_bytes"] for r in rows)
            print(f"- {a} took {seconds:.2f} seconds to index and used {size/2**20:.2f} MiB serialized.")
    print("\n<details><summary>Recall changes by company</summary>\n")
    print("| Company | Better | Tied | Worse | Change (pp) |\n|---|---:|---:|---:|---:|")
    for company, d in sorted(diff.items()):
        print(f"| {company} | {sum(x>0 for x in d)} | {d.count(0)} | {sum(x<0 for x in d)} | {100*sum(d)/len(d):+.2f} |")
    print("\n</details>\n")


print("# Dense retrieval and reciprocal rank fusion\n")
report("FinQA evidence units", "finqa", "summary")
report("FinanceBench development pages", "pages", "page_summary")
