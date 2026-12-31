"""Prepare predeclared evidence conditions and issuer-disjoint validation cases."""
import hashlib
import json
from pathlib import Path

from answer_cases import FINBENCH_TICKERS, ROOT, dev_cases, order, read_lines
from answer_eval import anchor_text, pack, selected_windows
from excerpts import blocks, excerpt_candidates, pack_excerpts
from router import route_query
from structured import FieldBM25

DIAGNOSTIC_IDS = {"financebench_id_00605", "financebench_id_02987", "financebench_id_03029"}
FINRANK_SHA = "bf03090f4fbedc14d4794749e950f4d9ff2003959f57b3e397e3468774c09caf"
BUDGET = 768


def heldout():
    source = ROOT / "finrank.jsonl"
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != FINRANK_SHA:
            raise ValueError("FinRank checksum mismatch")
    manifest = json.loads(Path("finrank_holdout.json").read_text())
    previous = FINBENCH_TICKERS | {r["group_id"] for r in read_lines("results/answer_fresh.jsonl")}
    previous |= {r["id"].split("/")[0] for r in json.loads(Path("data/finqa.json").read_text())}
    selected = {r["id"]: r for r in read_lines(source) if r["id"] in manifest}
    if set(selected) != set(manifest):
        raise ValueError("Holdout manifest does not match the pinned source")
    for cid, label in sorted(manifest.items(), key=lambda item: item[1]["ticker"]):
        case = selected[cid]
        ticker = case["ticker"]
        assert label["ticker"] == ticker and ticker not in previous
        assert len(case["passages"]) == 1 and case["reasoning_type"] == "Quantitative"
        gold, = case["passages"]
        gold_id = gold["passage_id"]
        pool = sorted([gold, *case["hard_negatives"]], key=lambda p: order(p["passage_id"]))
        units = [f"{p.get('ticker', ticker)} {p.get('doc_type', case['doc_type'])} "
                 f"({p.get('year', case['year'])})\n{p['text']}" for p in pool]
        positive = next(i for i, p in enumerate(pool) if p["passage_id"] == gold_id)
        needle = anchor_text(label["answer"])
        if needle not in anchor_text(units[positive]).split():
            raise ValueError(f"Scalar missing from gold passage for {cid}")
        yield dict(case_id=cid, group_id=ticker, question=case["question"], answer=label["answer"],
                   unit=label["unit"], units=units, anchors={str(positive): [needle]})


def diagnostic():
    reviewed = json.loads(Path("passage_anchors.json").read_text())
    for case in dev_cases():
        if case["case_id"] in DIAGNOSTIC_IDS:
            yield dict(case, anchors=reviewed[case["case_id"]])


def matched(case, excerpts):
    by_page = {}
    for excerpt in excerpts:
        by_page.setdefault(str(excerpt["page"]), []).append(anchor_text(excerpt["text"]))
    return {(page, i) for page, phrases in case["anchors"].items()
            for i, phrase in enumerate(phrases)
            if any(f" {anchor_text(phrase)} " in f" {text} " for text in by_page.get(page, []))}


def expected(case):
    return {(p, i) for p, anchors in case["anchors"].items() for i, _ in enumerate(anchors)}


def gold_packet(case):
    packet = []
    for page, phrases in case["anchors"].items():
        parsed = blocks(case["units"][int(page)])
        seen = set()
        for phrase in phrases:
            local = anchor_text(phrase)
            for i, block in enumerate(parsed):
                if local in anchor_text(block.text):
                    if i not in seen:
                        text = f"{block.header}\n{block.text}" if block.header else block.text
                        packet.append(dict(id=len(packet)+1, page=int(page), text=text))
                        seen.add(i)
                    break
    if matched(case, packet) != expected(case):
        raise ValueError(f"Cannot match sourced gold lines for {case['case_id']}")
    return packet


def make_packets(case, cohort, count):
    ranking = route_query(FieldBM25(case["units"]), case["question"], k=15)["ranking"]
    pages = [p for p, _ in ranking]
    top = pages[:5]
    candidates = excerpt_candidates(case["question"], case["units"], pages)
    packed, _, _ = pack_excerpts(candidates, top, top, count, BUDGET)
    if cohort == "diagnostic":
        raw = [dict(id=i+1, page=page, text=case["units"][page]) for i, page in enumerate(top)]
        return dict(gold=gold_packet(case), retrieved=raw, packed=packed)
    windows = selected_windows(case["question"], case["units"], pages)
    legacy, _, _ = pack(windows, set(top), token_count=count)
    return dict(legacy=legacy, packed=packed)
