"""Track 2 evaluation: lexical-first contextual BGE-small hybrid and blind FinQA transfer."""
from collections import defaultdict
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
from time import perf_counter, perf_counter_ns

import faiss
from dense import Dense, Encoder
from evaldesign.hillclimb import paired_bootstrap
from evaldesign.spec import load_spec
from fusion import EXCLUDED
from grade import grade
from passages import pool, split_page_contextual
from queries import strip_boilerplate
from structured import FieldBM25, rrf, search_decomposed
from tokenizers import Tokenizer

DEV_ARMS = ("structured", "hybrid_minilm", "bge_ctx_top15", "hybrid_bge")
FINQA_ARMS = ("structured", "bge_dense", "hybrid_bge")


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def git_rev(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def finqa_with_filename():
    source = Path("data/finqa.json").read_bytes()
    if hashlib.sha256(source).hexdigest() != "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51":
        raise ValueError("FinQA checksum mismatch")
    for r in json.loads(source):
        ticker = r["id"].split("/")[0]
        if ticker in EXCLUDED:
            continue
        units = {f"text_{i}": t for i, t in enumerate(r["pre_text"] + r["post_text"])}
        header = r["table"][0]
        units["table_0"] = " | ".join(header)
        for i, row in enumerate(r["table"][1:], 1):
            units[f"table_{i}"] = " | ".join(f"{h}: {v}" for h, v in zip(header, row, strict=True))
        yield r["id"], ticker, r["filename"], units, r["qa"]["question"], list(r["qa"]["gold_inds"])


def _compare(arms_map, baseline_map, cand):
    boot = paired_bootstrap(baseline_map, arms_map[cand], n_bootstrap=10000, seed=42)
    better = sum(arms_map[cand][cid]["outcome"] > baseline_map[cid]["outcome"] for cid in arms_map[cand])
    tied = sum(arms_map[cand][cid]["outcome"] == baseline_map[cid]["outcome"] for cid in arms_map[cand])
    worse = sum(arms_map[cand][cid]["outcome"] < baseline_map[cid]["outcome"] for cid in arms_map[cand])
    return dict(**boot, better=better, tied=tied, worse=worse)


def eval_dev():
    archived_t1 = {r["case_id"]: r["arms"]["structured"] for r in read_lines("results/track1_dev.jsonl")}
    archived_dev = json.loads(Path("results/dev.json").read_text())["runs"]
    archived_pages = {r["case_id"]: r["arms"] for r in read_lines("results/pages.jsonl")}
    archived_chunks = {r["case_id"]: r for r in read_lines("results/chunks.jsonl")}

    dev_ids = set(json.loads(Path("splits.json").read_text())["dev"])
    cases = [r for r in read_lines("data/questions.jsonl") if r["financebench_id"] in dev_ids]
    assert len(cases) == len(dev_ids) == 62

    minilm = Encoder.from_model("minilm")
    bge = Encoder.from_model("bge-small")
    tok = Tokenizer.from_str(bge.tokenizer.to_str())
    tok.no_padding()
    tok.no_truncation()
    limit = bge.max_length - 2
    minilm_root = Path("data/passages")

    rows = []
    build_totals = dict(bge_s=0.0, bge_bytes=0, bge_passages=0, unique_pages=0, filings=0)
    page_encode_times = []
    grouped = [(doc, list(grp)) for doc, grp in groupby(sorted(cases, key=lambda r: r["doc_name"]), lambda r: r["doc_name"])]

    with open("results/track2_dev.jsonl", "x") as out:
        for idx, (doc, group) in enumerate(grouped, 1):
            texts = json.loads(Path("data", doc + ".json").read_text())["pages"]
            field_bm = FieldBM25(texts)

            m_meta = json.loads((minilm_root / (doc + ".json")).read_text())
            m_idx = Dense.from_index(faiss.read_index(str(minilm_root / (doc + ".faiss"))), minilm)

            # Collect union of Track 1 top-15 candidate pages across all queries on this filing.
            query_lex = {}
            needed_pages = set()
            for r in group:
                cid, q = r["financebench_id"], r["question"]
                lex_20 = search_decomposed(field_bm, q, k=20)
                query_lex[cid] = lex_20
                needed_pages.update(p for p, _ in lex_20[:15])

            # Contextualize & encode each unique candidate page once with BGE-small.
            doc_parts, doc_parents = [], []
            for p in sorted(needed_pages):
                for part in split_page_contextual(texts[p], tok, limit=limit, overlap=48):
                    assert len(tok.encode(part, add_special_tokens=False).ids) <= limit
                    doc_parts.append(part)
                    doc_parents.append(p)
            t0 = perf_counter()
            doc_vecs = bge.encode(doc_parts)
            encode_s = perf_counter() - t0
            page_encode_times.append(encode_s)
            doc_bytes = doc_vecs.nbytes

            build = dict(
                bge_s=encode_s,
                bge_bytes=doc_bytes,
                bge_passages=len(doc_parts),
                unique_pages=len(needed_pages),
                pages=len(texts),
            )
            build_totals["bge_s"] += encode_s
            build_totals["bge_bytes"] += doc_bytes
            build_totals["bge_passages"] += len(doc_parts)
            build_totals["unique_pages"] += len(needed_pages)
            build_totals["filings"] += 1

            # Map physical page -> row indices into doc_vecs for fast per-query top-15 slicing.
            page_rows = defaultdict(list)
            for row_i, p in enumerate(doc_parents):
                page_rows[p].append(row_i)

            for r in group:
                cid, q = r["financebench_id"], r["question"]
                q_clean = strip_boilerplate(q)
                gold = sorted({e["evidence_page_num"] for e in r["evidence"]})
                gold_set = set(gold)
                size = len(texts)
                lex_20 = query_lex[cid]
                lex_15 = lex_20[:15]
                cand_pages = [p for p, _ in lex_15]
                row_ids = [ri for p in cand_pages for ri in page_rows[p]]
                sub_vecs = doc_vecs[row_ids]
                sub_parents = [doc_parents[ri] for ri in row_ids]
                sub_idx = faiss.IndexFlatIP(384)
                sub_idx.add(sub_vecs)
                b_dense = Dense.from_index(sub_idx, bge)

                # Warmup once per branch
                _ = search_decomposed(field_bm, q, k=20)
                _ = pool(m_idx.search(q_clean, m_idx.index.ntotal), m_meta["parents"])[0]
                _ = pool(b_dense.search(q_clean, len(sub_parents)), sub_parents)[0]

                t_lex = []
                for _ in range(11):
                    s = perf_counter_ns()
                    _ = search_decomposed(field_bm, q, k=20)
                    t_lex.append((perf_counter_ns() - s) / 1e6)
                lex_ms = median(t_lex)

                t_b, t_hm, t_hb = [], [], []
                for _ in range(3):
                    s0 = perf_counter_ns()
                    m_sem, _ = pool(m_idx.search(q_clean, m_idx.index.ntotal), m_meta["parents"])
                    hm_10 = rrf(lex_20, m_sem[:20], k=10, constant=12, weights=(1.0, 0.35))
                    s1 = perf_counter_ns()
                    t_hm.append(lex_ms + (s1 - s0) / 1e6)

                    b0 = perf_counter_ns()
                    b_sem, _ = pool(b_dense.search(q_clean, len(sub_parents)), sub_parents)
                    b1 = perf_counter_ns()
                    hb_10 = rrf(lex_15, b_sem, k=10, constant=12, weights=(1.0, 0.45))
                    b2 = perf_counter_ns()
                    t_b.append((b1 - b0) / 1e6)
                    t_hb.append(lex_ms + (b2 - b0) / 1e6)

                ranked = {
                    "structured": (lex_20[:5], lex_ms, None, len(gold_set & set(cand_pages)) / len(gold_set)),
                    "hybrid_minilm": (hm_10[:5], median(t_hm), [p for p, _ in hm_10], None),
                    "bge_ctx_top15": (b_sem[:5], median(t_b), [p for p, _ in b_sem[:10]],
                                      len(gold_set & set(cand_pages)) / len(gold_set)),
                    "hybrid_bge": (hb_10[:5], median(t_hb), [p for p, _ in hb_10],
                                   len(gold_set & set(cand_pages)) / len(gold_set)),
                }
                scores = {}
                for arm, (pairs, ms, p10, p15) in ranked.items():
                    pages = [p for p, _ in pairs]
                    entry = dict(group_id=r["company"], pages=pages, ms=ms, **grade(pages, gold, size))
                    if p10 is not None:
                        entry["pool10"] = len(gold_set & set(p10)) / len(gold_set)
                    if p15 is not None:
                        entry["pool15"] = p15
                    scores[arm] = entry

                assert scores["structured"]["pages"] == archived_t1[cid]["pages"], (
                    f"Dev replay mismatch for {cid} (structured)"
                )

                row = dict(case_id=cid, group_id=r["company"], doc=doc,
                           question_type=r["question_type"], gold=gold, size=size,
                           build=build, arms=scores)
                rows.append(row)
                print(json.dumps(row), file=out, flush=True)

            if idx % 5 == 0 or idx == len(grouped):
                print(f"[dev] {idx}/{len(grouped)} filings | {build_totals['unique_pages']} cand pages | "
                      f"{build_totals['bge_passages']} passages | {build_totals['bge_s']:.1f}s encode", flush=True)

    arms_map = {a: {r["case_id"]: r["arms"][a] for r in rows} for a in DEV_ARMS}
    metrics = {}
    for arm, cases_map in arms_map.items():
        times = sorted(c["ms"] for c in cases_map.values())
        m = {k: mean(c[k] for c in cases_map.values()) for k in ("outcome", "complete", "rr", "ndcg")}
        m.update(p50=median(times), p95=times[math.ceil(.95 * len(times)) - 1])
        if arm != "structured":
            m["pool10"] = mean(c["pool10"] for c in cases_map.values())
        if "pool15" in next(iter(cases_map.values())):
            m["pool15"] = mean(c["pool15"] for c in cases_map.values())
        metrics[arm] = m

    focus_map = {cid: dict(group_id=archived_dev["focus"][cid]["group_id"],
                           outcome=archived_dev["focus"][cid]["score"]["outcome"]) for cid in archived_t1}
    rrf_map = {cid: dict(group_id=archived_dev["focus"][cid]["group_id"],
                         outcome=archived_pages[cid]["rrf"]["outcome"]) for cid in archived_t1}
    fus_map = {cid: dict(group_id=archived_dev["focus"][cid]["group_id"],
                         outcome=archived_chunks[cid]["fusion"]["outcome"]) for cid in archived_t1}

    comparisons = {}
    for cand in ("hybrid_minilm", "bge_ctx_top15", "hybrid_bge"):
        comparisons[cand] = {
            "structured": _compare(arms_map, arms_map["structured"], cand),
            "focus": _compare(arms_map, focus_map, cand),
            "rrf": _compare(arms_map, rrf_map, cand),
            "fusion": _compare(arms_map, fus_map, cand),
        }

    by_type = defaultdict(lambda: defaultdict(list))
    for r in rows:
        qt = r["question_type"]
        for arm in DEV_ARMS:
            by_type[qt][arm].append(r["arms"][arm]["outcome"])

    build_totals["amortized_encode_s_per_query"] = build_totals["bge_s"] / len(rows)
    return dict(
        n_cases=len(rows),
        n_groups=len({r["group_id"] for r in rows}),
        metrics=metrics,
        comparisons=comparisons,
        build=build_totals,
        by_type={qt: dict(n=len(vals["structured"]), **{a: mean(vals[a]) for a in DEV_ARMS})
                 for qt, vals in sorted(by_type.items())},
    )


def eval_finqa():
    archived_t1 = {r["case_id"]: r["arms"]["structured"] for r in read_lines("results/track1_finqa.jsonl")}
    archived_fq = {r["case_id"]: r["arms"] for r in read_lines("results/finqa.jsonl")}
    bge = Encoder.from_model("bge-small")

    cache = {}
    build_totals = dict(bge_s=0.0, bge_bytes=0, unique_pages=0, total_cases=0)
    rows = []
    with open("results/track2_finqa.jsonl", "x") as out:
        for cid, ticker, filename, units, query, labels in finqa_with_filename():
            keys, texts = list(units), list(units.values())
            gold = [keys.index(k) for k in labels]
            q_clean = strip_boilerplate(query)
            field_bm = FieldBM25(texts)

            cache_key = (filename, tuple(texts))
            if cache_key not in cache:
                t0 = perf_counter()
                dense = Dense(texts, bge)
                elapsed = perf_counter() - t0
                nbytes = faiss.serialize_index(dense.index).nbytes
                cache[cache_key] = (dense, elapsed, nbytes)
                build_totals["bge_s"] += elapsed
                build_totals["bge_bytes"] += nbytes
                build_totals["unique_pages"] += 1
                if build_totals["unique_pages"] % 50 == 0:
                    print(f"[finqa] {build_totals['unique_pages']} unique pages | {build_totals['bge_s']:.1f}s encode",
                          flush=True)
            dense, b_s, b_bytes = cache[cache_key]
            build_totals["total_cases"] += 1

            _ = search_decomposed(field_bm, query, k=20)
            _ = dense.search(q_clean, 20)

            t_lex, t_bge, t_hyb = [], [], []
            for _ in range(3):
                s0 = perf_counter_ns()
                lex_20 = search_decomposed(field_bm, query, k=20)
                s1 = perf_counter_ns()
                sem_20 = dense.search(q_clean, 20)
                s2 = perf_counter_ns()
                hyb_5 = rrf(lex_20, sem_20, k=5, constant=12, weights=(1.0, 0.45))
                s3 = perf_counter_ns()
                t_lex.append((s1 - s0) / 1e6)
                t_bge.append((s2 - s1) / 1e6)
                t_hyb.append((s1 - s0 + s3 - s1) / 1e6)

            ranked = {
                "structured": (lex_20[:5], median(t_lex)),
                "bge_dense": (sem_20[:5], median(t_bge)),
                "hybrid_bge": (hyb_5, median(t_hyb)),
            }
            scores = {}
            for arm, (pairs, ms) in ranked.items():
                ids = [i for i, _ in pairs[:5]]
                res = dict(group_id=ticker, pages=[keys[i] for i in ids], ms=ms, **grade(ids, gold, len(keys)))
                res["missing"] = [keys[i] for i in res["missing"]]
                scores[arm] = res

            assert scores["structured"]["pages"] == archived_t1[cid]["pages"], (
                f"FinQA replay mismatch for {cid} (structured)"
            )
            row = dict(case_id=cid, group_id=ticker, gold=labels, size=len(keys),
                       build=dict(bge_s=b_s, bge_bytes=b_bytes), arms=scores)
            rows.append(row)
            print(json.dumps(row), file=out, flush=True)

    print(f"[finqa] done: {build_totals['unique_pages']} unique pages | {build_totals['bge_s']:.1f}s encode", flush=True)
    assert len(rows) == len(archived_t1) == 768
    arms_map = {a: {r["case_id"]: r["arms"][a] for r in rows} for a in FINQA_ARMS}
    metrics = {}
    for arm, cases_map in arms_map.items():
        times = sorted(c["ms"] for c in cases_map.values())
        m = {k: mean(c[k] for c in cases_map.values()) for k in ("outcome", "complete", "rr", "ndcg")}
        m.update(p50=median(times), p95=times[math.ceil(.95 * len(times)) - 1])
        metrics[arm] = m

    raw_map = {cid: dict(group_id=archived_fq[cid]["raw"]["group_id"],
                         outcome=archived_fq[cid]["raw"]["outcome"]) for cid in archived_fq}
    minilm_map = {cid: dict(group_id=archived_fq[cid]["dense"]["group_id"],
                            outcome=archived_fq[cid]["dense"]["outcome"]) for cid in archived_fq}
    comparisons = {}
    for cand in ("bge_dense", "hybrid_bge"):
        comparisons[cand] = {
            "raw": _compare(arms_map, raw_map, cand),
            "structured": _compare(arms_map, arms_map["structured"], cand),
            "minilm_dense": _compare(arms_map, minilm_map, cand),
        }

    return dict(n_cases=len(rows), n_groups=len({r["group_id"] for r in rows}),
                metrics=metrics, comparisons=comparisons, build=build_totals)


def main():
    load_spec("contract.json")
    dev_summary = eval_dev()
    finqa_summary = eval_finqa()
    summary = dict(
        retrieval_lab_rev=git_rev("../retrieval-lab"),
        eval_skill_rev=git_rev("../eval-skill"),
        dev=dev_summary,
        finqa=finqa_summary,
    )
    Path("results/track2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("TRACK2_EVAL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
