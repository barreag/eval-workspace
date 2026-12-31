"""Fixed-candidate FinanceBench comparison with no label-assisted inputs."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

from grade import grade


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def load_cases():
    dev = json.loads(Path("splits.json").read_text())["dev"]
    archived = read_lines("results/chunks.jsonl")
    if sorted(r["case_id"] for r in archived) != sorted(dev):
        raise ValueError("Expected exactly the frozen development cases")
    dev_ids = set(dev)
    raw = {r["financebench_id"]: r for r in read_lines("data/questions.jsonl")
           if r["financebench_id"] in dev_ids}
    for row in archived:
        question = raw[row["case_id"]]
        assert question["doc_name"] == row["doc"]
        cache = json.loads(Path("data/passages", row["doc"] + ".json").read_text())
        assert cache["pages"] == row["build"]["pages"]
        candidates = []
        for candidate in row["candidates"]:
            page, passage = candidate["page"], candidate["passage"]
            assert cache["parents"][passage] == page
            candidates.append((page, cache["parts"][passage]))
        assert candidates and [p for p, _ in candidates[:5]] == row["fusion"]["pages"]
        yield row, question, candidates


def run():
    from cross import CrossEncoder, MODEL_DIRS

    output = Path("results/rerankers.jsonl")
    if output.exists():
        raise FileExistsError("Archive the existing reranker result before replaying")
    models = {name: CrossEncoder.from_model(name) for name in MODEL_DIRS}
    records = []
    for i, (row, item, candidates) in enumerate(load_cases()):
        question = item["question"]
        if i == 0:
            for model in models.values():
                model.rerank(question, candidates)
        result = {}
        order = list(models) if i % 2 == 0 else list(reversed(models))
        for name in order:
            start = perf_counter()
            ranked = models[name].rerank(question, candidates, k=len(candidates))
            ms = 1000 * (perf_counter() - start)
            pages = [p for p, _ in ranked[:5]]
            assert {p for p, _ in ranked} == {p for p, _ in candidates}
            result[name] = dict(pages=pages, ranking=ranked, ms=ms,
                                **grade(pages, row["gold"], row["build"]["pages"]))
        if result["minilm"]["pages"] != row["cross"]["pages"]:
            raise ValueError(f"MiniLM ranking drift on {row['case_id']}")
        records.append(dict(case_id=row["case_id"], company=item["company"], gold=row["gold"],
                            fusion=row["fusion"], **result))
        if (i+1) % 10 == 0:
            print(f"Scored {i+1} queries", file=sys.stderr, flush=True)
    output.write_text("".join(json.dumps(row) + "\n" for row in records))
    artifacts = {}
    for name, directory in MODEL_DIRS.items():
        files = list((Path("../retrieval-lab/data") / directory).glob("*"))
        artifacts[name] = {}
        for file in files:
            if file.name not in ("model_quantized.onnx", "tokenizer.json"):
                continue
            with file.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            artifacts[name][file.name] = dict(bytes=file.stat().st_size, sha256=digest)
    Path("results/reranker_artifacts.json").write_text(json.dumps(artifacts, indent=2) + "\n")


if __name__ == "__main__":
    run()
