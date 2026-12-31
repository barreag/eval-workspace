"""Cache local indexes in separate per-filing files for the development replay."""
import json
import sys
from pathlib import Path
from time import perf_counter
import faiss
from dense import Encoder
from passages import Passages


def build(worker=0, workers=1):
    root = Path("data/passages")
    root.mkdir(exist_ok=True)
    ids = set(json.loads(Path("splits.json").read_text())["dev"])
    cases = list(map(json.loads, Path("data/dev.jsonl").read_text().splitlines()))
    assert ids == {r["case_id"] for r in cases}
    docs = sorted({r["doc"] for r in cases})
    encoder = Encoder()
    for doc in docs[worker::workers]:
        path = root / (doc+".json")
        if path.exists():
            continue
        texts = json.loads(Path("data", doc+".json").read_text())["pages"]
        start = perf_counter()
        passages = Passages(texts, encoder)
        elapsed = perf_counter()-start
        faiss.write_index(passages.dense.index, str(path.with_suffix(".faiss")))
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(parts=passages.parts, parents=passages.parents,
                                        seconds=elapsed, pages=len(texts))))
        temp.replace(path)
        print(doc, len(passages.parts), round(elapsed, 1), flush=True)


if __name__ == "__main__":
    build(*map(int, sys.argv[1:]))
