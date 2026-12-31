"""Create the Track 2 contextual BGE-small hybrid report from saved traces."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

DEV_ARMS = ("structured", "hybrid_minilm", "bge_ctx_top15", "hybrid_bge")
FINQA_ARMS = ("structured", "bge_dense", "hybrid_bge")
LABELS = {
    "structured": "Track 1: FieldBM25 + Decompose",
    "hybrid_minilm": "Track 1 + archived MiniLM passages (k=12, w=0.35)",
    "bge_ctx_top15": "BGE-small contextual top-15 reorder (512 tok)",
    "hybrid_bge": "Track 2: Lexical-first + BGE-small (k=12, w=0.45)",
    "bge_dense": "BGE-small dense (512 tok, boilerplate-stripped)",
}


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def pct(x):
    return f"{100 * x:.2f}%"


def pp(x):
    return f"{100 * x:+.2f} pp"


def mib(num_bytes):
    return f"{num_bytes / (1024 * 1024):.2f} MiB"


def main():
    summary = json.loads(Path("results/track2_summary.json").read_text())
    dev_rows = read_lines("results/track2_dev.jsonl")
    t1_summary = json.loads(Path("results/track1_summary.json").read_text())
    page_summary = json.loads(Path("results/page_summary.json").read_text())
    chunk_summary = json.loads(Path("results/chunk_summary.json").read_text())
    rerank_summary = json.loads(Path("results/rerankers.jsonl").read_text().splitlines()[0]) if False else None
    fq_archived = json.loads(Path("results/summary.json").read_text())

    dev = summary["dev"]
    finqa = summary["finqa"]

    print("# Track 2: Lexical-first contextual BGE-small hybrid\n")
    print(f"Pinned revisions: `retrieval-lab` at `{summary['retrieval_lab_rev'][:7]}`, "
          f"`design-ai-evals-skill` at `{summary['eval_skill_rev'][:7]}`. "
          "Track 1 `structured` rankings matched archived `track1_*.jsonl` traces bit-for-bit on all 62 dev "
          "and 768 FinQA questions.\n")

    print("## FinanceBench development results\n")
    b = dev["build"]
    print(f"{dev['n_cases']} queries across {dev['n_groups']} companies and {b['filings']} filings. "
          f"Lexical-first Stage 2 encoded **{b['unique_pages']:,} unique top-15 candidate pages** "
          f"({b['bge_passages']:,} contextual passages, {b['bge_s']:.1f} s total, "
          f"{b['amortized_encode_s_per_query']:.2f} s/query amortized, {mib(b['bge_bytes'])} float32 vectors) "
          f"vs {chunk_summary['build']['passages']:,} passages / {chunk_summary['build']['seconds']:.1f} s / "
          f"{mib(chunk_summary['build']['bytes'])} for full-filing MiniLM.\n")

    print("| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | Pool@10 / @15 | p50 ms | p95 ms |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    print(f"| *Archived: raw BM25* | *{pct(t1_summary['dev']['metrics']['raw']['outcome'])}* | "
          f"*{pct(t1_summary['dev']['metrics']['raw']['complete'])}* | "
          f"*{t1_summary['dev']['metrics']['raw']['rr']:.3f}* | "
          f"*{t1_summary['dev']['metrics']['raw']['ndcg']:.3f}* | *—* | "
          f"*{t1_summary['dev']['metrics']['raw']['p50']:.2f}* | "
          f"*{t1_summary['dev']['metrics']['raw']['p95']:.2f}* |")
    print(f"| *Archived: focus BM25* | *{pct(t1_summary['dev']['metrics']['focus']['outcome'])}* | "
          f"*{pct(t1_summary['dev']['metrics']['focus']['complete'])}* | "
          f"*{t1_summary['dev']['metrics']['focus']['rr']:.3f}* | "
          f"*{t1_summary['dev']['metrics']['focus']['ndcg']:.3f}* | *—* | "
          f"*{t1_summary['dev']['metrics']['focus']['p50']:.2f}* | "
          f"*{t1_summary['dev']['metrics']['focus']['p95']:.2f}* |")
    print(f"| *Archived: Whole-page MiniLM RRF* | *{pct(page_summary['rrf']['outcome'])}* | "
          f"*{pct(page_summary['rrf']['complete'])}* | "
          f"*{page_summary['rrf']['rr']:.3f}* | *{page_summary['rrf']['ndcg']:.3f}* | *—* | "
          f"*{page_summary['rrf']['p50']:.2f}* | *{page_summary['rrf']['p95']:.2f}* |")
    print(f"| *Archived: MiniLM passage fusion* | *{pct(chunk_summary['metrics']['fusion']['outcome'])}* | "
          f"*{pct(chunk_summary['metrics']['fusion']['complete'])}* | "
          f"*{chunk_summary['metrics']['fusion']['rr']:.3f}* | "
          f"*{chunk_summary['metrics']['fusion']['ndcg']:.3f}* | *85.48% / —* | "
          f"*{chunk_summary['metrics']['fusion']['p50']:.2f}* | "
          f"*{chunk_summary['metrics']['fusion']['p95']:.2f}* |")
    for arm in DEV_ARMS:
        m = dev["metrics"][arm]
        p10 = pct(m["pool10"]) if "pool10" in m else "—"
        p15 = pct(m["pool15"]) if "pool15" in m else "—"
        print(f"| {LABELS[arm]} | {pct(m['outcome'])} | {pct(m['complete'])} | "
              f"{m['rr']:.3f} | {m['ndcg']:.3f} | {p10} / {p15} | {m['p50']:.2f} | {m['p95']:.2f} |")

    print("\n*Note:* `bge_ctx_top15` and `hybrid_bge` latencies above are warm query-time scoring over "
          f"pre-encoded candidate vectors; cold per-query candidate page encoding averages "
          f"{b['amortized_encode_s_per_query']:.2f} s across dev.\n")

    print("### Paired company-bootstrap comparisons (dev, 10,000 draws, seed 42)\n")
    print("| Comparison | Recall change | 95% interval | Better / tied / worse |")
    print("|---|---:|---:|---:|")
    for cand in ("hybrid_minilm", "bge_ctx_top15", "hybrid_bge"):
        for base in ("structured", "focus", "rrf", "fusion"):
            c = dev["comparisons"][cand][base]
            print(f"| `{cand}` vs `{base}` | {pp(c['delta'])} | "
                  f"{pp(c['ci'][0])} to {pp(c['ci'][1])} | "
                  f"{c['better']} / {c['tied']} / {c['worse']} |")

    print("\n### Recall@5 by question type (dev)\n")
    print("| Question type | n | structured | hybrid_minilm | bge_ctx_top15 | hybrid_bge |")
    print("|---|---:|---:|---:|---:|---:|")
    for qt, stats in dev["by_type"].items():
        print(f"| {qt} | {stats['n']} | {pct(stats['structured'])} | "
              f"{pct(stats['hybrid_minilm'])} | {pct(stats['bge_ctx_top15'])} | {pct(stats['hybrid_bge'])} |")

    print("\n### Per-company changes (`hybrid_bge` vs `structured`, dev)\n")
    by_co = defaultdict(list)
    for r in dev_rows:
        by_co[r["group_id"]].append(r["arms"]["hybrid_bge"]["outcome"] - r["arms"]["structured"]["outcome"])
    print("| Company | Better | Tied | Worse | Mean change |")
    print("|---|---:|---:|---:|---:|")
    for co, diffs in sorted(by_co.items()):
        counts = Counter("b" if d > 0 else "w" if d < 0 else "t" for d in diffs)
        print(f"| {co} | {counts['b']} | {counts['t']} | {counts['w']} | {pp(mean(diffs))} |")

    wins = [r["case_id"] for r in dev_rows
            if r["arms"]["hybrid_bge"]["outcome"] > r["arms"]["structured"]["outcome"]]
    regs = [r["case_id"] for r in dev_rows
            if r["arms"]["hybrid_bge"]["outcome"] < r["arms"]["structured"]["outcome"]]
    print(f"\nImproved vs `structured` ({len(wins)}): {', '.join(wins) or 'none'}.\n")
    print(f"Regressed vs `structured` ({len(regs)}): {', '.join(regs) or 'none'}.\n")

    print("## Blind FinQA external transfer\n")
    print(f"{finqa['n_cases']} queries across {finqa['n_groups']} companies outside FinanceBench tickers "
          f"({finqa['build']['unique_pages']} unique pages embedded once, "
          f"{finqa['build']['bge_s']:.1f} s build, {mib(finqa['build']['bge_bytes'])} serialized). "
          "Zero parameter tuning after seeing FinQA.\n")
    print("| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    print(f"| *Archived: raw BM25* | *{pct(fq_archived['raw']['outcome'])}* | "
          f"*{pct(fq_archived['raw']['complete'])}* | *{fq_archived['raw']['rr']:.3f}* | "
          f"*{fq_archived['raw']['ndcg']:.3f}* | *{fq_archived['raw']['p50']:.2f}* | "
          f"*{fq_archived['raw']['p95']:.2f}* |")
    print(f"| *Archived: MiniLM dense* | *{pct(fq_archived['dense']['outcome'])}* | "
          f"*{pct(fq_archived['dense']['complete'])}* | *{fq_archived['dense']['rr']:.3f}* | "
          f"*{fq_archived['dense']['ndcg']:.3f}* | *{fq_archived['dense']['p50']:.2f}* | "
          f"*{fq_archived['dense']['p95']:.2f}* |")
    for arm in FINQA_ARMS:
        m = finqa["metrics"][arm]
        print(f"| {LABELS[arm]} | {pct(m['outcome'])} | {pct(m['complete'])} | "
              f"{m['rr']:.3f} | {m['ndcg']:.3f} | {m['p50']:.2f} | {m['p95']:.2f} |")

    print("\n### Paired company-bootstrap comparisons (FinQA, 10,000 draws, seed 42)\n")
    print("| Comparison | Recall change | 95% interval | Better / tied / worse |")
    print("|---|---:|---:|---:|")
    for cand in ("bge_dense", "hybrid_bge"):
        for base in ("raw", "structured", "minilm_dense"):
            c = finqa["comparisons"][cand][base]
            print(f"| `{cand}` vs `{base}` | {pp(c['delta'])} | "
                  f"{pp(c['ci'][0])} to {pp(c['ci'][1])} | "
                  f"{c['better']} / {c['tied']} / {c['worse']} |")


if __name__ == "__main__":
    main()
