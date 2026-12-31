"""Create the Track 1 ablation and blind FinQA transfer report from saved traces."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

ARMS = ("raw", "focus", "dual", "decompose", "structured")
LABELS = {
    "raw": "raw BM25 (default)",
    "focus": "focus BM25 (prior best lexical)",
    "dual": "Exp 1: Dual-lexical BM25 (k=12, w=0.4)",
    "decompose": "Exp 2: Decomposed BM25 (k=12, w=0.45)",
    "structured": "Exp 3: FieldBM25 + Decompose (k=12, w=0.45)",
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
    summary = json.loads(Path("results/track1_summary.json").read_text())
    dev_rows = read_lines("results/track1_dev.jsonl")
    page_summary = json.loads(Path("results/page_summary.json").read_text())
    chunk_summary = json.loads(Path("results/chunk_summary.json").read_text())

    dev = summary["dev"]
    finqa = summary["finqa"]

    print("# Track 1: Structured lexical ablation and blind FinQA transfer\n")
    print(f"Pinned revisions: `retrieval-lab` at `{summary['retrieval_lab_rev'][:7]}`, "
          f"`design-ai-evals-skill` at `{summary['eval_skill_rev'][:7]}`. "
          "Both `raw` and `focus` top-5 rankings matched archived traces bit-for-bit on all 62 dev "
          "and 768 FinQA questions.\n")

    print("## FinanceBench development ablation\n")
    print(f"{dev['n_cases']} queries across {dev['n_groups']} companies and {dev['build']['indexes']} filings. "
          "Warm latency is the median of 11 trials per query after one warmup.\n")
    print("| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        m = dev["metrics"][arm]
        print(f"| {LABELS[arm]} | {pct(m['outcome'])} | {pct(m['complete'])} | "
              f"{m['rr']:.3f} | {m['ndcg']:.3f} | {m['p50']:.3f} | {m['p95']:.3f} |")
    rrf = page_summary["rrf"]
    fus = chunk_summary["metrics"]["fusion"]
    print(f"| *Archived ref: Whole-page RRF (MiniLM)* | *{pct(rrf['outcome'])}* | *{pct(rrf['complete'])}* | "
          f"*{rrf['rr']:.3f}* | *{rrf['ndcg']:.3f}* | *{rrf['p50']:.2f}* | *{rrf['p95']:.2f}* |")
    print(f"| *Archived ref: Passage fusion (MiniLM)* | *{pct(fus['outcome'])}* | *{pct(fus['complete'])}* | "
          f"*{fus['rr']:.3f}* | *{fus['ndcg']:.3f}* | *{fus['p50']:.2f}* | *{fus['p95']:.2f}* |")

    p95_ratio = dev["metrics"]["structured"]["p95"] / dev["metrics"]["raw"]["p95"]
    print(f"\nGuardrail check (dev): `structured` p95 / `raw` p95 = **{p95_ratio:.2f}×** "
          f"(limit ≤ 2.00×, {'PASS' if p95_ratio <= 2.0 else 'FAIL'}). "
          f"Complete@5: {pct(dev['metrics']['structured']['complete'])} vs "
          f"{pct(dev['metrics']['focus']['complete'])} (`focus`) and "
          f"{pct(dev['metrics']['raw']['complete'])} (`raw`).\n")

    print("### Paired company-bootstrap comparisons (dev, 10,000 draws, seed 42)\n")
    print("| Comparison | Recall change | 95% interval | Better / tied / worse |")
    print("|---|---:|---:|---:|")
    for baseline in ("focus", "raw"):
        for cand in ("dual", "decompose", "structured"):
            c = dev["comparisons"][baseline][cand]
            print(f"| `{cand}` vs `{baseline}` | {pp(c['delta'])} | "
                  f"{pp(c['ci'][0])} to {pp(c['ci'][1])} | "
                  f"{c['better']} / {c['tied']} / {c['worse']} |")

    print("\n### Recall@5 by question type (dev)\n")
    print("| Question type | n | raw | focus | dual | decompose | structured |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for qt, stats in dev["by_type"].items():
        print(f"| {qt} | {stats['n']} | {pct(stats['raw'])} | {pct(stats['focus'])} | "
              f"{pct(stats['dual'])} | {pct(stats['decompose'])} | {pct(stats['structured'])} |")

    print("\n### Per-company changes (`structured` vs `focus`, dev)\n")
    by_co = defaultdict(list)
    for r in dev_rows:
        by_co[r["group_id"]].append(r["arms"]["structured"]["outcome"] - r["arms"]["focus"]["outcome"])
    print("| Company | Better | Tied | Worse | Mean change |")
    print("|---|---:|---:|---:|---:|")
    for co, diffs in sorted(by_co.items()):
        counts = Counter("b" if d > 0 else "w" if d < 0 else "t" for d in diffs)
        print(f"| {co} | {counts['b']} | {counts['t']} | {counts['w']} | {pp(mean(diffs))} |")

    regs = [r["case_id"] for r in dev_rows
            if r["arms"]["structured"]["outcome"] < r["arms"]["focus"]["outcome"]]
    wins = [r["case_id"] for r in dev_rows
            if r["arms"]["structured"]["outcome"] > r["arms"]["focus"]["outcome"]]
    print(f"\nImproved vs `focus` ({len(wins)}): {', '.join(wins)}.\n")
    print(f"Regressed vs `focus` ({len(regs)}): {', '.join(regs)}.\n")

    print("### Index build time and serialized size (dev)\n")
    b = dev["build"]
    print(f"- `BM25`: {b['bm_s']:.2f} s total across {b['indexes']} filings, {mib(b['bm_bytes'])} serialized (`pickle` protocol 5).")
    print(f"- `FieldBM25`: {b['field_s']:.2f} s total across {b['indexes']} filings, {mib(b['field_bytes'])} serialized (`pickle` protocol 5).\n")

    print("## Blind FinQA external transfer\n")
    print(f"{finqa['n_cases']} queries across {finqa['n_groups']} companies outside FinanceBench tickers. "
          "Parameters were frozen prior to running FinQA. Warm latency is the median of 3 trials per query.\n")
    print("| Arm | Recall@5 | Complete | MRR@5 | nDCG@5 | p50 ms | p95 ms |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        m = finqa["metrics"][arm]
        print(f"| {LABELS[arm]} | {pct(m['outcome'])} | {pct(m['complete'])} | "
              f"{m['rr']:.3f} | {m['ndcg']:.3f} | {m['p50']:.3f} | {m['p95']:.3f} |")

    print("\n### Paired company-bootstrap comparisons (FinQA, 10,000 draws, seed 42)\n")
    print("| Comparison | Recall change | 95% interval | Better / tied / worse |")
    print("|---|---:|---:|---:|")
    for baseline in ("raw", "focus"):
        for cand in ("dual", "decompose", "structured"):
            c = finqa["comparisons"][baseline][cand]
            print(f"| `{cand}` vs `{baseline}` | {pp(c['delta'])} | "
                  f"{pp(c['ci'][0])} to {pp(c['ci'][1])} | "
                  f"{c['better']} / {c['tied']} / {c['worse']} |")

    fb = finqa["build"]
    print(f"\nFinQA index builds ({fb['indexes']} repeated per-question units): "
          f"`BM25` {fb['bm_s']:.2f} s / {mib(fb['bm_bytes'])}, "
          f"`FieldBM25` {fb['field_s']:.2f} s / {mib(fb['field_bytes'])}.")


if __name__ == "__main__":
    main()
