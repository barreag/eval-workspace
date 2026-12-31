"""Frozen case selection for the paired answer experiment."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

ROOT = Path("data/answer_eval")
FINBENCH_TICKERS = set(
    "MMM AES AMD ATVI ADBE AMZN AMCR AXP AWK BBY SQ XYZ BA CVS KO GLW COST FL GIS JPM "
    "JNJ KHC LMT MGM MSFT NFLX NKE PYPL PEP PFE ULTA VZ WMT".split()
)
SHA256 = {
    "docfinqa.json": "0ebf95ccc719e72f45333e256928c90e8fa7a9a81f226dcb38ad7b3a48a3ff42",
    "finqa-test.json": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
}
NUM = re.compile(r"[-+−]?\s*(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def normalized(s):
    return " ".join(s.casefold().split()).rstrip("?").strip()


def order(case_id):
    return hashlib.sha256(("answer-eval-v1:" + case_id).encode()).hexdigest()


def checked(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256[path.name]:
            raise ValueError(f"Hash mismatch: {path}")
    return json.loads(path.read_text())


def filing_units(context, words=460):
    """Build reproducible pseudo-pages from a full filing with no physical page markers."""
    text = context.replace(r"\n", "\n").replace(r"\t", "\t")
    offsets = [m.start() for m in re.finditer(r"\S+", text)]
    return [text[i:j].strip() for i, j in zip(offsets[::words], offsets[words::words] + [len(text)])]


def fresh_cases():
    excluded = FINBENCH_TICKERS | {
        row["id"].split("/")[0] for row in json.loads(Path("data/finqa.json").read_text())
    }
    by_question = defaultdict(list)
    for row in checked(ROOT / "finqa-test.json"):
        by_question[normalized(row["qa"]["question"])].append(row)
    picked = {}
    for item in checked(ROOT / "docfinqa.json"):
        linked = by_question[normalized(item["Question"])]
        if len(linked) != 1:
            continue
        row = linked[0]
        case_id = row["id"]
        group = case_id.split("/")[0]
        answer = str(row["qa"]["answer"])
        clean_answer = answer.strip().replace("$", "").strip().removesuffix("%").strip()
        if group in excluded or not NUM.fullmatch(clean_answer) or not row["qa"]["gold_inds"]:
            continue
        if group in picked and order(case_id) >= order(picked[group]["case_id"]):
            continue
        anchors = []
        for key, text in row["qa"]["gold_inds"].items():
            if key.startswith("table_"):
                label, *values = row["table"][int(key.split("_")[1])]
                anchors.append({"label": label, "values": values})
            else:
                anchors.append({"text": text})
        picked[group] = dict(case_id=case_id, group_id=group, question=item["Question"],
                             answer=answer, anchors=anchors, context=item["Context"])
    for group, row in sorted(picked.items()):
        text = row.pop("context")
        yield dict(row, units=filing_units(text), suite="fresh")


def dev_cases():
    # Up to four ranking misses and six successful queries, frozen before generation.
    rows = {row["case_id"]: row for row in read_lines("results/router_dev.jsonl")}
    ids = set(json.loads(Path("splits.json").read_text())["dev"])
    assert set(rows) == ids
    cases = [row for row in read_lines("data/questions.jsonl") if row["financebench_id"] in ids]
    numeric = []
    for row in cases:
        answer = str(row["answer"])
        if row["financebench_id"] == "financebench_id_00605":
            # The remaining numeric miss adds a fiscal-calendar explanation
            # after its scalar answer. Preserve the original question.
            answer = answer.split("%", maxsplit=1)[0] + "%"
        clean_answer = answer.strip().replace("$", "").strip().removesuffix("%").strip()
        if NUM.fullmatch(clean_answer) and len({e["evidence_page_num"] for e in row["evidence"]}) >= 1:
            numeric.append(dict(row, answer=answer))
    numeric.sort(key=lambda r: order(r["financebench_id"]))
    chosen = []
    for success, count in ((False, 4), (True, 6)):
        chosen.extend([q for q in numeric if bool(rows[q["financebench_id"]]["arms"]["slot"]["complete"])
                       == success][:count])
    for row in chosen:
        units = json.loads(Path("data", row["doc_name"] + ".json").read_text())["pages"]
        yield dict(case_id=row["financebench_id"], group_id=row["company"],
                   question=row["question"], answer=row["answer"], units=units,
                   gold_pages=rows[row["financebench_id"]]["gold"], suite="dev")
