"""Track 3 evaluation: improved PDF parsing (PyMuPDF-structured, Docling) and PageIndex tree."""
import argparse
import hashlib
from itertools import groupby
import json
from math import ceil
import os
from pathlib import Path
import resource
from statistics import median
import sys
from time import perf_counter, perf_counter_ns, sleep

from answer_cases import ROOT as ANSWER_ROOT, read_lines
from answer_eval import BUDGET, coverage, expected, score_response
from answer_v2 import SCHEMA_V2
from case_study_eval import GROQ_MODEL, dollar_estimate, extract, hosted_request, request_body
from excerpts import excerpt_candidates, pack_excerpts
from grade import grade
from parsing import load_parsed, parse_filing, parse_filing_from_pages, save_parsed
from router import search_slot_reserved
from structured import FieldBM25
from tree import (
    TreeNode,
    build_tree_with_meta,
    flatten,
    pageindex_prompt,
    parse_llm_selection,
    search_pageindex,
)

TRACK3_DIR = Path("data/track3")
P1_DIR = TRACK3_DIR / "pymupdf_structured"
DOCLING_DIR = TRACK3_DIR / "docling"
GROQ_NAV_MODEL = "openai/gpt-oss-20b"
# Published Groq list prices per 1M tokens: (input, cached_input, output)
# Source: https://console.groq.com/docs/models
NAV_RATES = (0.17, 0.09, 0.36)

DOCLING_SLICE5 = [
    "ULTABEAUTY_2023Q4_EARNINGS",
    "MGMRESORTS_2022Q4_EARNINGS",
    "JOHNSON_JOHNSON_2022Q4_EARNINGS",
    "FOOTLOCKER_2022_8K_dated_2022-08-19",
    "BESTBUY_2023_10K",
]
DOCLING_FULL11 = [
    "ULTABEAUTY_2023Q4_EARNINGS",
    "MGMRESORTS_2022Q4_EARNINGS",
    "JOHNSON_JOHNSON_2022Q4_EARNINGS",
    "FOOTLOCKER_2022_8K_dated_2022-08-19",
    "NIKE_2019_10K",
    "GENERALMILLS_2020_10K",
    "MGMRESORTS_2020_10K",
    "AMERICANWATERWORKS_2020_10K",
    "3M_2018_10K",
    "ACTIVISIONBLIZZARD_2019_10K",
    "BESTBUY_2023_10K",
]


def nav_usd(inp, out, cached):
    a, b, c = NAV_RATES
    return ((inp - cached) * a + cached * b + out * c) / 1_000_000


def dev_questions():
    ids = set(json.loads(Path("splits.json").read_text())["dev"])
    rows = [r for r in read_lines("data/questions.jsonl") if r["financebench_id"] in ids]
    assert len(rows) == 62
    return rows


def cache_p1():
    rows = dev_questions()
    docs = sorted({r["doc_name"] for r in rows})
    P1_DIR.mkdir(parents=True, exist_ok=True)
    meta = {}
    t_total = perf_counter()
    total_pages = 0
    for doc in docs:
        cached = json.loads(Path("data", f"{doc}.json").read_text())["pages"]
        pdf = Path("data", f"{doc}.pdf")
        out_path = P1_DIR / f"{doc}.json"
        parsed = parse_filing(pdf, parser="pymupdf-structured")
        assert len(parsed.pages) == len(cached), f"Page count mismatch on {doc}: {len(parsed.pages)} != {len(cached)}"
        save_parsed(parsed, out_path)
        nodes, src = build_tree_with_meta(parsed)
        meta[doc] = {
            "pages": len(parsed.pages),
            "build_ms": parsed.build_ms,
            "headings": len(parsed.headings),
            "toc_entries": len(parsed.toc),
            "tree_source": src,
            "tree_nodes": len(flatten(nodes)),
            "table_lines": sum(ln.startswith("|") for pg in parsed.pages for ln in pg.splitlines()),
        }
        total_pages += len(parsed.pages)
        print(f"P1 {doc}: {len(parsed.pages)}p {parsed.build_ms:.0f}ms src={src} nodes={meta[doc]['tree_nodes']} tbl={meta[doc]['table_lines']}", flush=True)
    summary = {
        "docs": len(docs),
        "total_pages": total_pages,
        "total_build_s": perf_counter() - t_total,
        "sec_per_page": (perf_counter() - t_total) / max(1, total_pages),
        "by_doc": meta,
    }
    (TRACK3_DIR / "p1_build_meta.json").write_text(json.dumps(summary, indent=2))
    print(f"Cached P1: {len(docs)} docs, {total_pages} pages in {summary['total_build_s']:.2f}s")


def cache_docling(cohort):
    docs = DOCLING_SLICE5 if cohort == "slice5" else DOCLING_FULL11
    DOCLING_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = TRACK3_DIR / "docling_build_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"by_doc": {}}
    for doc in docs:
        out_path = DOCLING_DIR / f"{doc}.json"
        cached = json.loads(Path("data", f"{doc}.json").read_text())["pages"]
        if out_path.exists() and doc in meta["by_doc"]:
            print(f"Docling skip (cached) {doc}", flush=True)
            continue
        pdf = Path("data", f"{doc}.pdf")
        t0 = perf_counter()
        parsed = parse_filing(pdf, parser="docling")
        elapsed_s = perf_counter() - t0
        assert len(parsed.pages) == len(cached), f"Docling page count mismatch {doc}: {len(parsed.pages)} != {len(cached)}"
        save_parsed(parsed, out_path)
        nodes, src = build_tree_with_meta(parsed)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        meta["by_doc"][doc] = {
            "pages": len(parsed.pages),
            "build_s": elapsed_s,
            "sec_per_page": elapsed_s / max(1, len(parsed.pages)),
            "peak_rss_mb": rss_mb,
            "headings": len(parsed.headings),
            "tree_source": src,
            "tree_nodes": len(flatten(nodes)),
            "table_lines": sum(ln.startswith("|") for pg in parsed.pages for ln in pg.splitlines()),
        }
        meta["cohort"] = cohort
        meta["total_pages"] = sum(v["pages"] for v in meta["by_doc"].values())
        meta["total_build_s"] = sum(v["build_s"] for v in meta["by_doc"].values())
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"Docling {doc}: {len(parsed.pages)}p in {elapsed_s:.1f}s ({elapsed_s/len(parsed.pages):.2f}s/p) rss={rss_mb:.0f}MB src={src} tbl={meta['by_doc'][doc]['table_lines']}", flush=True)


def timed_call(fn):
    fn()  # warmup
    samples = []
    res = None
    for _ in range(11):
        t0 = perf_counter_ns()
        res = fn()
        samples.append((perf_counter_ns() - t0) / 1e6)
    return res, median(samples)


def eval_dev():
    baseline = {r["case_id"]: r for r in read_lines("results/router_dev.jsonl")}
    p1_meta = json.loads((TRACK3_DIR / "p1_build_meta.json").read_text())
    cases = dev_questions()
    out_rows = []
    for doc, group in groupby(sorted(cases, key=lambda r: r["doc_name"]), lambda r: r["doc_name"]):
        raw_pages = json.loads(Path("data", f"{doc}.json").read_text())["pages"]
        p1_parsed = load_parsed(P1_DIR / f"{doc}.json")
        assert len(p1_parsed.pages) == len(raw_pages)
        # Raw parser tree (uses embedded bookmarks from P1 since raw JSON omits toc).
        raw_parsed = parse_filing_from_pages(raw_pages, toc=p1_parsed.toc, parser="pymupdf")
        raw_nodes, raw_src = build_tree_with_meta(raw_parsed)
        p1_nodes, p1_src = build_tree_with_meta(p1_parsed)

        raw_idx = FieldBM25(raw_pages)
        p1_idx = FieldBM25(p1_parsed.pages)

        for r in group:
            cid, q = r["financebench_id"], r["question"]
            gold = sorted({e["evidence_page_num"] for e in r["evidence"]})
            gold_set = set(gold)
            size = len(raw_pages)

            b0_rank, b0_ms = timed_call(lambda: search_slot_reserved(raw_idx, q, k=5))
            b0_pages = [p for p, _ in b0_rank]
            assert b0_pages == baseline[cid]["arms"]["slot"]["pages"], f"B0 parity mismatch on {cid}"

            p1_rank, p1_ms = timed_call(lambda: search_slot_reserved(p1_idx, q, k=5))
            t1_raw, t1_raw_ms = timed_call(lambda: search_pageindex(raw_idx, raw_nodes, q, mode="hybrid", k=5))
            t1_strict, t1_strict_ms = timed_call(lambda: search_pageindex(p1_idx, p1_nodes, q, mode="strict", k=5))
            t1_hyb, t1_hyb_ms = timed_call(lambda: search_pageindex(p1_idx, p1_nodes, q, mode="hybrid", k=5))

            def pack_arm(ranking, ms):
                pgs = [p for p, _ in ranking]
                return dict(pages=pgs, ms=ms, **grade(pgs, gold, size))

            cand = set(t1_hyb["candidate_pages"])
            out_rows.append({
                "case_id": cid,
                "group_id": r["company"],
                "doc": doc,
                "question_type": r["question_type"],
                "gold": gold,
                "size": size,
                "tree_source_raw": raw_src,
                "tree_source_p1": p1_src,
                "tree_nodes_p1": len(flatten(p1_nodes)),
                "candidate_pages_t1": t1_hyb["candidate_pages"],
                "selected_nodes_t1": t1_hyb["selected_nodes"],
                "tree_hit_t1": int(gold_set.issubset(cand)),
                "tree_recall_t1": len(gold_set & cand) / len(gold_set),
                "arms": {
                    "B0": pack_arm(b0_rank, b0_ms),
                    "P1": pack_arm(p1_rank, p1_ms),
                    "T1_raw_hybrid": pack_arm(t1_raw["ranking"], t1_raw_ms),
                    "T1_strict": pack_arm(t1_strict["ranking"], t1_strict_ms),
                    "T1_hybrid": pack_arm(t1_hyb["ranking"], t1_hyb_ms),
                },
            })

    out_path = Path("results/track3_dev.jsonl")
    out_path.write_text("".join(json.dumps(r) + "\n" for r in out_rows))
    sources = {}
    for doc, m in p1_meta["by_doc"].items():
        sources[m["tree_source"]] = sources.get(m["tree_source"], 0) + 1
    stats = {
        "n_cases": len(out_rows),
        "docs": p1_meta["docs"],
        "total_pages": p1_meta["total_pages"],
        "p1_total_build_s": p1_meta["total_build_s"],
        "p1_sec_per_page": p1_meta["sec_per_page"],
        "tree_sources_p1": sources,
    }
    Path("results/track3_p1_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"Wrote {len(out_rows)} rows to {out_path}; tree_sources={sources}")


def eval_docling():
    meta = json.loads((TRACK3_DIR / "docling_build_meta.json").read_text())
    docs = set(meta["by_doc"])
    cases = [r for r in dev_questions() if r["doc_name"] in docs]
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ANSWER_ROOT / "qwen3-tokenizer.json"))
    count = lambda text: len(tok.encode(text, add_special_tokens=False).ids)

    rows = []
    for doc, group in groupby(sorted(cases, key=lambda r: r["doc_name"]), lambda r: r["doc_name"]):
        raw_pages = json.loads(Path("data", f"{doc}.json").read_text())["pages"]
        p1_parsed = load_parsed(P1_DIR / f"{doc}.json")
        p2_parsed = load_parsed(DOCLING_DIR / f"{doc}.json")
        assert len(p2_parsed.pages) == len(raw_pages) == len(p1_parsed.pages)
        p2_nodes, p2_src = build_tree_with_meta(p2_parsed)
        raw_idx = FieldBM25(raw_pages)
        p1_idx = FieldBM25(p1_parsed.pages)
        p2_idx = FieldBM25(p2_parsed.pages)
        for r in group:
            cid, q = r["financebench_id"], r["question"]
            gold = sorted({e["evidence_page_num"] for e in r["evidence"]})
            size = len(raw_pages)
            b0_r, b0_ms = timed_call(lambda: search_slot_reserved(raw_idx, q, k=5))
            p1_r, p1_ms = timed_call(lambda: search_slot_reserved(p1_idx, q, k=5))
            p2_r, p2_ms = timed_call(lambda: search_slot_reserved(p2_idx, q, k=5))
            t1_p2, t1_p2_ms = timed_call(lambda: search_pageindex(p2_idx, p2_nodes, q, mode="hybrid", k=5))

            def pack_stats(units, ranking):
                top5 = [p for p, _ in ranking]
                cands = excerpt_candidates(q, units, top5)
                pkt, _, ntok = pack_excerpts(cands, top5, top5, count, BUDGET)
                packed_gold = sorted(set(gold) & {e["page"] for e in pkt})
                return {"packed_complete": int(packed_gold == gold), "packed_tokens": ntok}

            def mk(ranking, ms, units):
                pgs = [p for p, _ in ranking]
                return dict(pages=pgs, ms=ms, **grade(pgs, gold, size), **pack_stats(units, ranking))

            rows.append({
                "case_id": cid,
                "group_id": r["company"],
                "doc": doc,
                "gold": gold,
                "size": size,
                "tree_source_p2": p2_src,
                "arms": {
                    "B0": mk(b0_r, b0_ms, raw_pages),
                    "P1": mk(p1_r, p1_ms, p1_parsed.pages),
                    "P2": mk(p2_r, p2_ms, p2_parsed.pages),
                    "T1_docling_hybrid": mk(t1_p2["ranking"], t1_p2_ms, p2_parsed.pages),
                },
            })
    out_path = Path("results/track3_docling.jsonl")
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path("results/track3_docling_stats.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {len(rows)} rows across {len(docs)} Docling filings to {out_path}")


def eval_llm(key_file):
    key = Path(key_file).read_text().strip() if key_file else os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("Missing GROQ_API_KEY or --key-file")
    url = "https://api.groq.com/openai/v1/chat/completions"
    baseline = {r["case_id"]: r for r in read_lines("results/track3_dev.jsonl")}
    cases = sorted(dev_questions(), key=lambda r: (r["doc_name"], r["financebench_id"]))
    out_path = Path("results/track3_llm_dev.jsonl")
    prior = read_lines(out_path) if out_path.exists() else []
    done = {r["case_id"] for r in prior}

    cache = {}
    for i, r in enumerate(cases):
        cid, q, doc = r["financebench_id"], r["question"], r["doc_name"]
        if cid in done:
            continue
        if doc not in cache:
            p1_parsed = load_parsed(P1_DIR / f"{doc}.json")
            nodes, src = build_tree_with_meta(p1_parsed)
            cache[doc] = (FieldBM25(p1_parsed.pages), nodes, src, len(p1_parsed.pages))
        p1_idx, nodes, src, size = cache[doc]
        gold = baseline[cid]["gold"]
        gold_set = set(gold)

        messages, schema = pageindex_prompt(nodes, q, max_nodes=4)
        payload = {
            "model": GROQ_NAV_MODEL,
            "messages": messages,
            "max_completion_tokens": 512,
            "reasoning_effort": "low",
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "pageindex_nav", "strict": True, "schema": schema},
            },
        }
        t0 = perf_counter()
        invalid = False
        try:
            resp = hosted_request(url, payload, key, retry=True)
            raw = resp["choices"][0]["message"].get("content") or ""
            usage = resp.get("usage", {})
            inp = usage.get("prompt_tokens", 0)
            out = usage.get("completion_tokens", 0)
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            served = resp.get("model", GROQ_NAV_MODEL)
        except RuntimeError as exc:
            if "json_validate_failed" not in str(exc):
                raise
            raw, inp, out, cached, served, invalid = "", 0, 0, 0, GROQ_NAV_MODEL, True
        elapsed_ms = 1000 * (perf_counter() - t0)

        sel = parse_llm_selection(raw, nodes, max_nodes=4) if not invalid else []
        strict_res = search_pageindex(p1_idx, nodes, q, selected_nodes=sel, mode="strict", k=5)
        hyb_res = search_pageindex(p1_idx, nodes, q, selected_nodes=sel, mode="hybrid", k=5)
        cand = set(hyb_res["candidate_pages"])
        st_pages = [p for p, _ in strict_res["ranking"]]
        hy_pages = [p for p, _ in hyb_res["ranking"]]
        rec = {
            "case_id": cid,
            "group_id": r["company"],
            "doc": doc,
            "gold": gold,
            "size": size,
            "model": GROQ_NAV_MODEL,
            "served_model": served,
            "tree_source_p1": src,
            "invalid": invalid,
            "selected_nodes": sel,
            "candidate_pages": hyb_res["candidate_pages"],
            "tree_hit": int(gold_set.issubset(cand)),
            "tree_recall": len(gold_set & cand) / len(gold_set),
            "input_tokens": inp,
            "output_tokens": out,
            "cached_tokens": cached,
            "latency_ms": elapsed_ms,
            "list_price_usd": nav_usd(inp, out, cached),
            "arms": {
                "T2_strict": dict(pages=st_pages, **grade(st_pages, gold, size)),
                "T2_hybrid": dict(pages=hy_pages, **grade(hy_pages, gold, size)),
            },
        }
        with out_path.open("a") as stream:
            print(json.dumps(rec), file=stream)
        print(f"LLM-PI {i+1}/62 {cid} inv={int(invalid)} hit={rec['tree_hit']} st={rec['arms']['T2_strict']['complete']} hy={rec['arms']['T2_hybrid']['complete']} tok={inp} {elapsed_ms:.0f}ms", flush=True)
        sleep(12)


def eval_answer(arm, key_file):
    """Replay the 7 frozen dev physical-page answer cases with the selected Track 3 arm."""
    from tokenizers import Tokenizer

    key = Path(key_file).read_text().strip() if key_file else os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("Missing GROQ_API_KEY or --key-file")
    url = "https://api.groq.com/openai/v1/chat/completions"

    tok = Tokenizer.from_file(str(ANSWER_ROOT / "qwen3-tokenizer.json"))
    count = lambda text: len(tok.encode(text, add_special_tokens=False).ids)

    base_ans = read_lines("results/answer_v2_dev_groq.jsonl")
    t3_dev = {r["case_id"]: r for r in read_lines("results/track3_dev.jsonl")}
    t3_llm = ({r["case_id"]: r for r in read_lines("results/track3_llm_dev.jsonl")}
              if Path("results/track3_llm_dev.jsonl").exists() else {})
    qs = {r["financebench_id"]: r for r in dev_questions()}

    out_path = Path("results/track3_answer_dev_groq.jsonl")
    prior = read_lines(out_path) if out_path.exists() else []
    done = {(r["case_id"], r["arm"]) for r in prior}

    for i, b in enumerate(base_ans):
        cid = b["case_id"]
        if (cid, arm) in done:
            continue
        qrow = qs[cid]
        doc = qrow["doc_name"]
        answer = str(qrow["answer"])
        if cid == "financebench_id_00605":
            answer = answer.split("%", maxsplit=1)[0] + "%"
        p1_parsed = load_parsed(P1_DIR / f"{doc}.json")
        if arm in t3_dev[cid]["arms"]:
            top5 = t3_dev[cid]["arms"][arm]["pages"]
        elif arm in t3_llm.get(cid, {}).get("arms", {}):
            top5 = t3_llm[cid]["arms"][arm]["pages"]
        else:
            raise ValueError(f"Unknown arm {arm} for {cid}")

        case = dict(case_id=cid, group_id=qrow["company"], question=qrow["question"],
                    answer=answer, gold_pages=b["target"])
        cands = excerpt_candidates(qrow["question"], p1_parsed.pages, top5)
        excerpts, context, ntok = pack_excerpts(cands, top5, top5, count, BUDGET)
        payload = request_body("groq", qrow["question"], context)
        t0 = perf_counter()
        resp = hosted_request(url, payload, key, retry=True)
        elapsed_ms = 1000 * (perf_counter() - t0)
        raw, inp, out, cached = extract("groq", resp)
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            parsed = {}
        if not isinstance(parsed, dict) or not isinstance(parsed.get("a"), str):
            parsed = {}
        scores = score_response(case, excerpts, parsed)
        rec = {
            "case_id": cid,
            "group_id": qrow["company"],
            "arm": arm,
            "model": GROQ_MODEL,
            "served_model": resp.get("model", GROQ_MODEL),
            "target": b["target"],
            "candidate_units": top5,
            "candidate_gold": sorted(set(b["target"]) & set(top5)),
            "packed_gold": sorted(coverage(case, excerpts)),
            "evidence_tokens": ntok,
            "context_sha256": hashlib.sha256(context.encode()).hexdigest(),
            "input_tokens": inp,
            "output_tokens": out,
            "cached_tokens": cached,
            "list_price_usd": dollar_estimate("groq", inp, out, cached),
            "latency_ms": elapsed_ms,
            "raw": raw,
            **scores,
        }
        with out_path.open("a") as stream:
            print(json.dumps(rec), file=stream)
        print(f"Answer {arm} {i+1}/7 {cid} num={rec['numeric_correct']} sup={rec['supported']} out={rec['outcome']}", flush=True)
        sleep(9)


def add_soft_diagnostics():
    """Append post-hoc soft-boost and router-gated PageIndex diagnostics (zero API calls)."""
    t3_dev = {r["case_id"]: r for r in read_lines("results/track3_dev.jsonl")}
    rdev = {r["case_id"]: r for r in read_lines("results/router_dev.jsonl")}
    qs = {r["financebench_id"]: r for r in dev_questions()}
    llm_path = Path("results/track3_llm_dev.jsonl")
    llm_rows = read_lines(llm_path)
    idx_cache = {}
    for r in llm_rows:
        cid, doc, gold, size = r["case_id"], r["doc"], r["gold"], r["size"]
        if doc not in idx_cache:
            raw_p = json.loads(Path("data", f"{doc}.json").read_text())["pages"]
            p1_p = load_parsed(P1_DIR / f"{doc}.json")
            nodes, _ = build_tree_with_meta(p1_p)
            idx_cache[doc] = (FieldBM25(raw_p), FieldBM25(p1_p.pages), nodes)
        b0_idx, p1_idx, nodes = idx_cache[doc]
        q = qs[cid]["question"]
        sel = r["selected_nodes"]
        sb0 = search_pageindex(b0_idx, nodes, q, selected_nodes=sel, mode="hybrid", k=5,
                               tree_weight=0.45, safety_weight=1.0)
        sp1 = search_pageindex(p1_idx, nodes, q, selected_nodes=sel, mode="hybrid", k=5,
                               tree_weight=0.45, safety_weight=1.0)
        sb0_pages = [p for p, _ in sb0["ranking"]]
        sp1_pages = [p for p, _ in sp1["ranking"]]
        r["arms"]["T2_soft_B0"] = dict(pages=sb0_pages, **grade(sb0_pages, gold, size))
        r["arms"]["T2_soft_P1"] = dict(pages=sp1_pages, **grade(sp1_pages, gold, size))
        use_t2 = rdev[cid]["risk_t1"] >= 0.623
        r["arms"]["T2_router_B0"] = dict(r["arms"]["T2_soft_B0"] if use_t2 else t3_dev[cid]["arms"]["B0"])
    llm_path.write_text("".join(json.dumps(r) + "\n" for r in llm_rows))
    print(f"Updated {len(llm_rows)} rows in {llm_path} with T2_soft_B0, T2_soft_P1, T2_router_B0")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cache-p1")
    cd = sub.add_parser("cache-docling")
    cd.add_argument("--cohort", choices=("slice5", "full11"), default="slice5")
    sub.add_parser("eval-dev")
    sub.add_parser("eval-docling")
    sub.add_parser("add-soft-diagnostics")
    el = sub.add_parser("eval-llm")
    el.add_argument("--key-file")
    ea = sub.add_parser("eval-answer")
    ea.add_argument("--arm", required=True)
    ea.add_argument("--key-file")
    args = p.parse_args()
    if args.cmd == "cache-p1":
        cache_p1()
    elif args.cmd == "cache-docling":
        cache_docling(args.cohort)
    elif args.cmd == "eval-dev":
        eval_dev()
    elif args.cmd == "eval-docling":
        eval_docling()
    elif args.cmd == "add-soft-diagnostics":
        add_soft_diagnostics()
    elif args.cmd == "eval-llm":
        eval_llm(args.key_file)
    elif args.cmd == "eval-answer":
        eval_answer(args.arm, args.key_file)
