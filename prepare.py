"""Cache extracted text locally, preserving physical PDF page order."""
import json
import sys
from pathlib import Path
from time import perf_counter
from retrieval import pages

split = sys.argv[1]
ids = json.loads(Path("splits.json").read_text())[split]
docs = {r["doc_name"] for r in map(json.loads, open("data/questions.jsonl"))
        if r["financebench_id"] in ids}
for doc in sorted(docs):
    start = perf_counter()
    texts = pages(Path("data", doc + ".pdf"))
    Path("data", doc + ".json").write_text(json.dumps(
        dict(pages=texts, parse_seconds=perf_counter()-start)))
