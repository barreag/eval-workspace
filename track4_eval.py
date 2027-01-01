"""Track 4: lazy Docling packing and PageIndex/cross-reference graph fusion."""
import argparse
from itertools import groupby
import json
from pathlib import Path
from statistics import median
from time import perf_counter, perf_counter_ns

from answer_cases import ROOT as ANSWER_ROOT, read_lines
from excerpts import excerpt_candidates, pack_excerpts
from grade import grade
from graph import search_graph_with_meta
from parsing import load_parsed, overlay_page_text, parse_filing_from_pages, refine_ranked_pages
from queries import strip_boilerplate
from router import search_slot_reserved
from structured import FieldBM25, rrf
from tree import build_tree_with_meta

TRACK3_DIR = Path("data/track3")
P1_DIR = TRACK3_DIR / "pymupdf_structured"
DOCLING_DIR = TRACK3_DIR / "docling"
BUDGET = 768
TREE_WEIGHT = 0.20


def timed_call(fn, samples=11):
    fn()
    times = []
    res = None
    for _ in range(samples):
        t0 = perf_counter_ns()
        res = fn()
        times.append((perf_counter_ns() - t0) / 1e6)
    return res, median(times)


def once_call(fn):
    fn()
    t0 = perf_counter_ns()
    res = fn()
    return res, (perf_counter_ns() - t0) / 1e6


def dev_questions():
    ids = set(json.loads(Path("splits.json").read_text())["dev"])
    rows = [r for r in read_lines("data/questions.jsonl") if r["financebench_id"] in ids]
    assert len(rows) == 62
    return rows


def pack_stats(question, units, ranking, count):
    top5 = [p for p, _ in ranking]
    cands = excerpt_candidates(question, units, top5)
    pkt, _, ntok = pack_excerpts(cands, top5, top5, count, BUDGET)
    return pkt, ntok


def arm_payload(ranking, ms, gold, size, question, units, count):
    pages = [p for p, _ in ranking]
    pkt, ntok = pack_stats(question, units, ranking, count)
    packed_gold = sorted(set(gold) & {e["page"] for e in pkt})
    return dict(
        pages=pages,
        ms=ms,
        **grade(pages, gold, size),
        packed_complete=int(packed_gold == gold),
        packed_tokens=ntok,
    )


def eval_dev():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(ANSWER_ROOT / "qwen3-tokenizer.json"))
    count = lambda text: len(tok.encode(text, add_special_tokens=False).ids)
    baseline = {r["case_id"]: r for r in read_lines("results/router_dev.jsonl")}
    encoder = None
    try:
        from dense import Encoder
        from passages import score_candidate_pages
        encoder = Encoder.from_model("bge-small")
    except Exception as exc:
        print(f"graph-hybrid skipped: {exc}", flush=True)

    rows = []
    cases = dev_questions()
    for doc, group in groupby(sorted(cases, key=lambda r: r["doc_name"]), lambda r: r["doc_name"]):
        raw_pages = json.loads(Path("data", f"{doc}.json").read_text())["pages"]
        p1_parsed = load_parsed(P1_DIR / f"{doc}.json")
        assert len(p1_parsed.pages) == len(raw_pages)
        raw_parsed = parse_filing_from_pages(raw_pages, toc=p1_parsed.toc, parser="pymupdf")
        nodes, tree_src = build_tree_with_meta(raw_parsed)
        index = FieldBM25(raw_pages)
        for r in group:
            cid, q = r["financebench_id"], r["question"]
            gold = sorted({e["evidence_page_num"] for e in r["evidence"]})
            size = len(raw_pages)
            b0_rank, b0_ms = timed_call(lambda: search_slot_reserved(index, q, k=5))
            b0_pages = [p for p, _ in b0_rank]
            assert b0_pages == baseline[cid]["arms"]["slot"]["pages"], f"B0 parity mismatch on {cid}"

            note, note_ms = timed_call(
                lambda: search_graph_with_meta(index, raw_pages, q, k=5)
            )
            tree, tree_ms = timed_call(
                lambda: search_graph_with_meta(
                    index, raw_pages, q, k=5, nodes=nodes, tree_weight=TREE_WEIGHT
                )
            )
            arms = {
                "B0": arm_payload(b0_rank, b0_ms, gold, size, q, raw_pages, count),
                "G_note": dict(
                    arm_payload(note[0], note_ms, gold, size, q, raw_pages, count),
                    hops=note[1]["hops"],
                    slot_pages=note[1]["slot_pages"],
                ),
                "G_tree": dict(
                    arm_payload(tree[0], tree_ms, gold, size, q, raw_pages, count),
                    hops=tree[1]["hops"],
                    selected_nodes=tree[1]["selected_nodes"],
                ),
            }
            if encoder is not None:
                def hybrid():
                    pool = search_graph_with_meta(
                        index, raw_pages, q, k=15, nodes=nodes, tree_weight=TREE_WEIGHT
                    )[0]
                    semantic, _ = score_candidate_pages(
                        raw_pages, [p for p, _ in pool], strip_boilerplate(q), encoder
                    )
                    return rrf(pool, semantic, k=5, constant=12, weights=(1.0, 0.45))

                hyb, hyb_ms = once_call(hybrid)
                arms["G_hybrid"] = arm_payload(hyb, hyb_ms, gold, size, q, raw_pages, count)

            rows.append({
                "case_id": cid,
                "group_id": r["company"],
                "doc": doc,
                "question_type": r["question_type"],
                "gold": gold,
                "size": size,
                "tree_source": tree_src,
                "arms": arms,
            })
            print(f"{cid} B0={arms['B0']['pages']} G_note={arms['G_note']['pages']}", flush=True)

    out_path = Path("results/track4_dev.jsonl")
    out_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"Wrote {len(rows)} rows to {out_path}")


def eval_pack():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(ANSWER_ROOT / "qwen3-tokenizer.json"))
    count = lambda text: len(tok.encode(text, add_special_tokens=False).ids)
    meta = json.loads((TRACK3_DIR / "docling_build_meta.json").read_text())
    docs = set(meta["by_doc"])
    cases = [r for r in dev_questions() if r["doc_name"] in docs]
    dev = {r["case_id"]: r for r in read_lines("results/track4_dev.jsonl")}
    rows = []
    for doc, group in groupby(sorted(cases, key=lambda r: r["doc_name"]), lambda r: r["doc_name"]):
        raw_pages = json.loads(Path("data", f"{doc}.json").read_text())["pages"]
        p2_parsed = load_parsed(DOCLING_DIR / f"{doc}.json")
        assert len(p2_parsed.pages) == len(raw_pages)
        for r in group:
            cid, q = r["financebench_id"], r["question"]
            gold = sorted({e["evidence_page_num"] for e in r["evidence"]})
            size = len(raw_pages)
            src = dev[cid]["arms"]
            b0_pages = src["B0"]["pages"]
            note_pages = src["G_note"]["pages"]
            b0_units = overlay_page_text(raw_pages, {p: p2_parsed.pages[p] for p in b0_pages})
            note_units = overlay_page_text(raw_pages, {p: p2_parsed.pages[p] for p in note_pages})

            def pack_arm(pages, units):
                ranking = [(p, 1.0 / (i + 1)) for i, p in enumerate(pages)]
                payload = arm_payload(ranking, 0.0, gold, size, q, units, count)
                payload["overlay_pages"] = pages
                return payload

            rows.append({
                "case_id": cid,
                "group_id": r["company"],
                "doc": doc,
                "gold": gold,
                "size": size,
                "arms": {
                    "B0": pack_arm(b0_pages, raw_pages),
                    "G_note": pack_arm(note_pages, raw_pages),
                    "L_docling_B0": pack_arm(b0_pages, b0_units),
                    "L_docling_G_note": pack_arm(note_pages, note_units),
                },
            })
    out_path = Path("results/track4_pack.jsonl")
    out_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"Wrote {len(rows)} packing rows to {out_path}")


def time_lazy_docling():
    cases = [r for r in dev_questions() if r["doc_name"] == "ULTABEAUTY_2023Q4_EARNINGS"]
    assert cases
    case = sorted(cases, key=lambda r: r["financebench_id"])[0]
    doc = case["doc_name"]
    raw_pages = json.loads(Path("data", f"{doc}.json").read_text())["pages"]
    index = FieldBM25(raw_pages)
    ranking, meta = search_graph_with_meta(index, raw_pages, case["question"], k=5)
    page_ids = [p for p, _ in ranking]
    pdf = Path("data", f"{doc}.pdf")
    t0 = perf_counter()
    refined, replacements, build_ms = refine_ranked_pages(pdf, raw_pages, page_ids, parser="docling")
    elapsed = perf_counter() - t0
    stats = {
        "case_id": case["financebench_id"],
        "doc": doc,
        "pages": page_ids,
        "full_filing_pages": len(raw_pages),
        "lazy_pages": len(page_ids),
        "elapsed_s": elapsed,
        "build_ms": build_ms,
        "sec_per_page": elapsed / max(1, len(page_ids)),
        "replacement_chars": {str(k): len(v) for k, v in replacements.items()},
        "unselected_unchanged": all(
            refined[i] == raw_pages[i] for i in range(len(raw_pages)) if i not in set(page_ids)
        ),
        "hops": meta["hops"],
    }
    Path("results/track4_lazy_docling.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["eval-dev", "eval-pack", "time-lazy-docling"])
    args = parser.parse_args()
    if args.cmd == "eval-dev":
        eval_dev()
    elif args.cmd == "eval-pack":
        eval_pack()
    else:
        time_lazy_docling()


if __name__ == "__main__":
    main()
