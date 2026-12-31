import json
from pathlib import Path
from collections import defaultdict

print("# FinanceBench query policy experiment\n")
for split in ["dev", "selection", "test"]:
    data = json.loads(Path("results", split+".json").read_text())
    print(f"## {split.title()}\n")
    print("| Policy | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, s in data["stats"].items():
        print(f"| {name} | {s['outcome']:.2%} | {s['complete']:.2%} | {s['rr']:.3f} | {s['ndcg']:.3f} | {s['p50']/1000:.3f} | {s['p95']/1000:.3f} |")
    builds = data["builds"].values()
    print(f"\n{len(builds)} filings, {sum(b['parse'] for b in builds):.2f} s parsing, "
          f"{sum(b['seconds'] for b in builds):.2f} s indexing, "
          f"{sum(b['bytes'] for b in builds)/2**20:.2f} MiB serialized.\n")
    c = data["comparison"]
    if c:
        print(f"Focus gained {100*c['delta']:.2f} percentage points. The paired 95% interval spans "
              f"{100*c['ci'][0]:.2f} to {100*c['ci'][1]:.2f} points across {c['n_groups']} companies.\n")
    groups = defaultdict(list)
    for cid, a in data["runs"]["raw"].items():
        b = data["runs"]["focus"][cid]
        groups[a["group_id"]].append(b["score"]["outcome"] - a["score"]["outcome"])
    print("| Company | Better | Tied | Worse | Mean change (pp) |\n|---|---:|---:|---:|---:|")
    for company, d in sorted(groups.items()):
        print(f"| {company} | {sum(x>0 for x in d)} | {d.count(0)} | {sum(x<0 for x in d)} | {100*sum(d)/len(d):+.1f} |")
    print()
