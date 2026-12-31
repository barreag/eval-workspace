import json
from pathlib import Path
from evaldesign.hillclimb import group_split

rows = [json.loads(line) for line in Path("data/questions.jsonl").read_text().splitlines()]
groups = group_split(rows, group_key="company", id_key="financebench_id", seed=42)
manifest = {s: [r["financebench_id"] for r in cases] for s, cases in groups.items()}
Path("splits.json").write_text(json.dumps(manifest, indent=2)+"\n")
for s, cases in groups.items():
    print(s, len(cases), len(set(r['company'] for r in cases)))
