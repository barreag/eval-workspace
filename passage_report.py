"""Summarize the diagnostic from archived output without loading models."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean


def report(original):
    rows = list(map(json.loads, Path("results/passage_diagnosis.jsonl").read_text().splitlines()))
    regressed = [r for r in rows if r["previously_regressed"]]
    print("# Did the reranker see the evidence?\n")
    print("## Annotated excerpts across development\n")
    print(f"{len(rows)} questions and {sum(len(r['gold']) for r in rows)} question–gold-page pairs. "
          "Counts require all strictly narrower label excerpts to match. Multiple excerpts can span passages.\n")
    candidates = {r["case_id"]: {str(c["page"]) for c in r["candidates"]}
                  for r in original}
    statuses = Counter(p["status"] for r in rows for i, p in r["excerpts"].items()
                       if i in candidates[r["case_id"]])
    print(f"Among the {sum(statuses.values())} gold pages in the top-ten pools:\n")
    print("| Excerpt status | Gold pages |\n|---|---:|")
    for k, label in [("selected", "All excerpts in selected passage"),
                     ("other_passage", "All excerpts in another existing passage"),
                     ("no_single_passage", "Aligned to page, no single passage covers all excerpts"),
                     ("alignment_failed", "One or more excerpts could not be matched"),
                     ("page_only", "No narrower excerpt available")]:
        print(f"| {label} | {statuses[k]} |")
    print("\n## Lost gold pages\n")
    old = {r["case_id"]: r for r in original}
    lost = Counter()
    for row in regressed:
        ranked = old[row["case_id"]]["fusion"]["pages"]
        for i in set(ranked).intersection(row["gold"]).difference(row["baseline"]["pages"]):
            status = row["manual"][str(i)]["status"]
            lost[status] += 1
    print(f"The {len(regressed)} queries with a net loss dropped {sum(lost.values())} gold pages "
          "from the fused top five. The audit uses manually chosen page-local evidence fragments "
          "from the original FinanceBench annotations, answers and filings.\n")
    print("| Evidence location | Lost gold pages |\n|---|---:|")
    for k, label in [("selected", "Already visible to reranker"),
                     ("other_passage", "Visible together in a different existing passage"),
                     ("no_single_passage", "Split across passages or across a chunk boundary")]:
        print(f"| {label} | {lost[k]} |")
    print("\n## Fixed-candidate replay on the regressions\n")
    print("| Input to cross-encoder | Recall@5 | Queries improved vs archived cross |")
    print("|---|---:|---:|")
    for key, label in [("baseline", "Original passage"),
                       ("existing", "Evidence-bearing existing passage where available"),
                       ("span_probe", "Existing passage or stitched evidence lines")]:
        recall = mean(r[key]["outcome"] for r in regressed)
        improved = sum(r[key]["outcome"] > r["baseline"]["outcome"] for r in regressed)
        print(f"| {label} | {recall:.2%} | {improved} |")
    fused = mean(old[r["case_id"]]["fusion"]["outcome"] for r in regressed)
    ceiling = mean(r["diagnosis"]["end_to_end_ceiling_gain"] + r["baseline"]["outcome"]
                   for r in regressed)
    print(f"\nFused top-five recall was {fused:.2%} on these cases. Perfect ordering "
          f"within the same ten candidates would reach {ceiling:.2%}.")
    print("\n| Case | Changed pages with existing chunks | Changed pages with span probe |"
          " Original recall | Existing recall | Span recall |")
    print("|---|---|---|---:|---:|---:|")
    for r in regressed:
        existing = ", ".join(map(str, r["existing_changed_pages"])) or "—"
        spans = ", ".join(map(str, r["span_changed_pages"])) or "—"
        print(f"| {r['case_id']} | {existing} | {spans} | {r['baseline']['outcome']:.2%} | "
              f"{r['existing']['outcome']:.2%} | {r['span_probe']['outcome']:.2%} |")

    print("\n## Check with independently scored candidates\n")
    print("Changing one pair in quantized batch inference also shifted logits for untouched "
          "pairs. Scoring every candidate separately controls for that effect. "
          "Compare each probe with the independently scored original passages.\n")
    print("| Input | Recall@5 | Better / tied / worse |\n|---|---:|---:|")
    for key in ("baseline", "existing", "span_probe"):
        scores = [r["independent"][key]["outcome"] for r in regressed]
        changes = [x - r["independent"]["baseline"]["outcome"] for r, x in zip(regressed, scores)]
        print(f"| {key} | {mean(scores):.2%} | {sum(x>0 for x in changes)} / "
              f"{changes.count(0)} / {sum(x<0 for x in changes)} |")


if __name__ == "__main__":
    original = list(map(json.loads, Path("results/chunks.jsonl").read_text().splitlines()))
    report(original)
