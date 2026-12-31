"""Evaluate multi-statement slot reservation and evaldesign.hitl runtime routing."""
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import mean, median
import subprocess
from time import perf_counter_ns

from evaldesign import hitl
from evaldesign.hillclimb import paired_bootstrap
from evaldesign.spec import load_spec
from grade import grade
from router import (
    AGNOSTIC_T1_WEIGHTS,
    T1_WEIGHTS,
    T2_AGNOSTIC_WEIGHTS,
    T2_DEV_WEIGHTS,
    extract_signals,
    search_slot_reserved,
)
from router_data import finqa_cases
from structured import FieldBM25, search_decomposed


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def git_rev(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def summarize_arm(cases_map):
    times = sorted(c["ms"] for c in cases_map.values())
    out = {m: mean(c[m] for c in cases_map.values()) for m in ("outcome", "complete", "rr", "ndcg")}
    out.update(p50=median(times), p95=times[math.ceil(.95 * len(times)) - 1])
    return out


def compare_maps(base_map, cand_map):
    boot = paired_bootstrap(base_map, cand_map, n_bootstrap=10000, seed=42)
    better = sum(cand_map[cid]["outcome"] > base_map[cid]["outcome"] for cid in cand_map)
    tied = sum(cand_map[cid]["outcome"] == base_map[cid]["outcome"] for cid in cand_map)
    worse = sum(cand_map[cid]["outcome"] < base_map[cid]["outcome"] for cid in cand_map)
    return dict(**boot, better=better, tied=tied, worse=worse)


def compact_fit(fitted):
    fm = fitted["fit_metrics"]
    return dict(
        status=fitted["status"],
        feasible=fitted["feasible"],
        policy_version=fitted["policy_version"],
        threshold=fitted["threshold"],
        escalate_all=fitted["escalate_all"],
        constraints=fitted["constraints"],
        fit_metrics=fm,
    )


def eval_dev():
    archived_t1 = {r["case_id"]: r["arms"]["structured"] for r in read_lines("results/track1_dev.jsonl")}
    archived_dev = json.loads(Path("results/dev.json").read_text())["runs"]
    archived_t2 = {r["case_id"]: r["arms"]["bge_ctx_top15"]["pages"] for r in read_lines("results/track2_dev.jsonl")}

    dev_ids = set(json.loads(Path("splits.json").read_text())["dev"])
    cases = [r for r in read_lines("data/questions.jsonl") if r["financebench_id"] in dev_ids]
    assert len(cases) == len(dev_ids) == 62

    rows = []
    dev_gate_b_records = []
    dev_gate_a_records = []
    with open("results/router_dev.jsonl", "x") as out:
        for doc, group in groupby(sorted(cases, key=lambda r: r["doc_name"]), lambda r: r["doc_name"]):
            texts = json.loads(Path("data", doc + ".json").read_text())["pages"]
            fbm = FieldBM25(texts)
            for r in group:
                cid, q = r["financebench_id"], r["question"]
                gold = sorted({e["evidence_page_num"] for e in r["evidence"]})
                size = len(texts)

                # Warmup
                _ = search_decomposed(fbm, q, k=5)
                _ = search_slot_reserved(fbm, q, k=5)

                t_struct, t_slot = [], []
                for _ in range(11):
                    s0 = perf_counter_ns()
                    p_struct = search_decomposed(fbm, q, k=5)
                    t_struct.append((perf_counter_ns() - s0) / 1e6)

                    s1 = perf_counter_ns()
                    p_slot = search_slot_reserved(fbm, q, k=5)
                    t_slot.append((perf_counter_ns() - s1) / 1e6)

                struct_pages = [p for p, _ in p_struct]
                slot_pages = [p for p, _ in p_slot]
                assert struct_pages == archived_t1[cid]["pages"], f"Dev replay mismatch for {cid}"

                signals = extract_signals(q, fbm, slot_pages, sem_pages=archived_t2[cid])
                risk_t1 = hitl.runtime_risk(
                    {k: signals[k] for k in T1_WEIGHTS},
                    T1_WEIGHTS,
                )
                risk_t2 = hitl.runtime_risk(
                    {k: signals[k] for k in T2_DEV_WEIGHTS},
                    T2_DEV_WEIGHTS,
                )
                s_struct = dict(group_id=r["company"], pages=struct_pages, ms=median(t_struct),
                                **grade(struct_pages, gold, size))
                s_slot = dict(group_id=r["company"], pages=slot_pages, ms=median(t_slot),
                              **grade(slot_pages, gold, size))
                row = dict(
                    case_id=cid, group_id=r["company"], doc=doc,
                    question_type=r["question_type"], gold=gold, size=size,
                    arms={"structured": s_struct, "slot": s_slot},
                    signals=signals, risk_t1=risk_t1, risk_t2=risk_t2,
                )
                rows.append(row)
                is_err = bool(s_slot["complete"] < 1)
                dev_gate_a_records.append(dict(case_id=cid, group_id=r["company"], risk=risk_t1,
                                               is_error=is_err, hard_rule=False))
                dev_gate_b_records.append(dict(case_id=cid, group_id=r["company"], risk=risk_t2,
                                               is_error=is_err, hard_rule=False))
                print(json.dumps(row), file=out, flush=True)

    struct_map = {r["case_id"]: r["arms"]["structured"] for r in rows}
    slot_map = {r["case_id"]: r["arms"]["slot"] for r in rows}
    raw_map = {cid: dict(group_id=archived_dev["raw"][cid]["group_id"],
                         outcome=archived_dev["raw"][cid]["score"]["outcome"]) for cid in struct_map}
    foc_map = {cid: dict(group_id=archived_dev["focus"][cid]["group_id"],
                         outcome=archived_dev["focus"][cid]["score"]["outcome"]) for cid in struct_map}

    # Gate B: fit post-slot-reserved router on FinanceBench dev across max escaped error targets.
    gate_b_fits = []
    for max_err in (0.05, 0.08, 0.10):
        fitted = hitl.fit(dev_gate_b_records, policy_version="router-v1",
                          max_escaped_error=max_err, capacity=0.60)
        esc_ids = {rec["case_id"] for rec in dev_gate_b_records
                   if hitl.decide(fitted, rec["case_id"], rec["risk"], False, "router-v1")["action"] == "escalate"}
        sim_90 = mean(max(slot_map[cid]["outcome"], 0.90) if cid in esc_ids else slot_map[cid]["outcome"]
                      for cid in slot_map)
        sim_100 = mean(1.0 if cid in esc_ids else slot_map[cid]["outcome"] for cid in slot_map)
        gate_b_fits.append(dict(max_escaped_error=max_err, sim_r5_90=sim_90, sim_r5_oracle=sim_100,
                                **compact_fit(fitted)))

    # Fit Gate A on dev (used strictly for cross-domain distribution-shift test on FinQA).
    dev_gate_a_fit = hitl.fit(dev_gate_a_records, policy_version="dev-t1-to-t2-v1",
                              max_escaped_error=0.10, capacity=0.40,
                              strategy="min_cost", review_cost=1.0, error_cost=6.0)

    # Multi-statement slice
    multi_ids = [r["case_id"] for r in rows if r["signals"]["multi_stmt"] == 1.0]
    incomplete_ids = [r["case_id"] for r in rows if r["arms"]["slot"]["complete"] < 1]

    summary = dict(
        n_cases=len(rows),
        n_groups=len({r["group_id"] for r in rows}),
        metrics={"structured": summarize_arm(struct_map), "slot": summarize_arm(slot_map)},
        comparisons={
            "slot_vs_structured": compare_maps(struct_map, slot_map),
            "slot_vs_focus": compare_maps(foc_map, slot_map),
            "slot_vs_raw": compare_maps(raw_map, slot_map),
        },
        multi_stmt=dict(
            n=len(multi_ids),
            structured=mean(struct_map[cid]["outcome"] for cid in multi_ids),
            slot=mean(slot_map[cid]["outcome"] for cid in multi_ids),
        ),
        incomplete_case_ids=incomplete_ids,
        gate_b_fits=gate_b_fits,
        dev_gate_a_fit=compact_fit(dev_gate_a_fit),
    )
    return summary, dev_gate_a_fit


def eval_finqa(dev_gate_a_fit):
    archived_t1 = {r["case_id"]: r["arms"]["structured"] for r in read_lines("results/track1_finqa.jsonl")}
    archived_t2 = {r["case_id"]: r["arms"] for r in read_lines("results/track2_finqa.jsonl")}

    fbm_cache = {}
    rows = []
    shift_records = []
    gate_a_records = []
    gate_b_records = []

    with open("results/router_finqa.jsonl", "x") as out:
        for cid, ticker, filename, units, query, labels in finqa_cases():
            keys, texts = list(units), list(units.values())
            gold = [keys.index(k) for k in labels]
            ck = (filename, tuple(texts))
            if ck not in fbm_cache:
                fbm_cache[ck] = FieldBM25(texts)
            fbm = fbm_cache[ck]

            _ = search_decomposed(fbm, query, k=5)
            _ = search_slot_reserved(fbm, query, k=5)
            t_struct, t_slot = [], []
            for _ in range(3):
                s0 = perf_counter_ns()
                p_struct = search_decomposed(fbm, query, k=5)
                t_struct.append((perf_counter_ns() - s0) / 1e6)
                s1 = perf_counter_ns()
                p_slot = search_slot_reserved(fbm, query, k=5)
                t_slot.append((perf_counter_ns() - s1) / 1e6)

            s_ids = [i for i, _ in p_struct]
            sl_ids = [i for i, _ in p_slot]
            s_pages = [keys[i] for i in s_ids]
            sl_pages = [keys[i] for i in sl_ids]
            assert s_pages == archived_t1[cid]["pages"], f"FinQA replay mismatch for {cid}"

            bge_pages = archived_t2[cid]["bge_dense"]["pages"]
            signals = extract_signals(query, fbm, s_pages, sem_pages=bge_pages)
            risk_dev_t1 = hitl.runtime_risk({k: signals[k] for k in T1_WEIGHTS}, T1_WEIGHTS)
            risk_ag_t1 = hitl.runtime_risk({k: signals[k] for k in AGNOSTIC_T1_WEIGHTS}, AGNOSTIC_T1_WEIGHTS)
            risk_ag_t2 = hitl.runtime_risk({k: signals[k] for k in T2_AGNOSTIC_WEIGHTS}, T2_AGNOSTIC_WEIGHTS)

            s_res = dict(group_id=ticker, pages=s_pages, ms=median(t_struct), **grade(s_ids, gold, len(keys)))
            s_res["missing"] = [keys[i] for i in s_res["missing"]]
            sl_res = dict(group_id=ticker, pages=sl_pages, ms=median(t_slot), **grade(sl_ids, gold, len(keys)))
            sl_res["missing"] = [keys[i] for i in sl_res["missing"]]

            row = dict(
                case_id=cid, group_id=ticker, gold=labels, size=len(keys),
                arms={"structured": s_res, "slot": sl_res},
                signals=signals,
                risk_dev_t1=risk_dev_t1,
                risk_ag_t1=risk_ag_t1,
                risk_ag_t2=risk_ag_t2,
            )
            rows.append(row)
            is_err_t1 = bool(s_res["complete"] < 1)
            is_err_hyb = bool(archived_t2[cid]["hybrid_bge"]["complete"] < 1)
            shift_records.append(dict(case_id=cid, group_id=ticker, risk=risk_dev_t1,
                                      is_error=is_err_t1, hard_rule=False))
            gate_a_records.append(dict(case_id=cid, group_id=ticker, risk=risk_ag_t1,
                                       is_error=is_err_t1, hard_rule=False))
            gate_b_records.append(dict(case_id=cid, group_id=ticker, risk=risk_ag_t2,
                                       is_error=is_err_hyb, hard_rule=False))
            print(json.dumps(row), file=out, flush=True)

    assert len(rows) == 768
    struct_map = {r["case_id"]: r["arms"]["structured"] for r in rows}
    slot_map = {r["case_id"]: r["arms"]["slot"] for r in rows}

    # Part B: Cross-domain distribution-shift check (Dev Gate A -> FinQA)
    shift_report = hitl.report(dev_gate_a_fit, shift_records)

    # Part C: Disjoint 44 fit / 44 blind test FinQA company split (enforced by hitl.report!)
    tickers = sorted({r["group_id"] for r in rows})
    fit_tickers = set(tickers[::2])
    test_tickers = set(tickers[1::2])
    assert len(fit_tickers) == 44 and len(test_tickers) == 44 and not (fit_tickers & test_tickers)

    fit_a = [r for r in gate_a_records if r["group_id"] in fit_tickers]
    test_a = [r for r in gate_a_records if r["group_id"] in test_tickers]
    fit_b = [r for r in gate_b_records if r["group_id"] in fit_tickers]
    test_b = [r for r in gate_b_records if r["group_id"] in test_tickers]

    gate_a_results = []
    for cap in (0.20, 0.35, 0.50):
        fitted = hitl.fit(fit_a, policy_version="finqa-gateA-v1", max_escaped_error=None,
                          capacity=cap, strategy="min_cost", review_cost=1.0, error_cost=6.0)
        rep = hitl.report(fitted, test_a)
        routed_map = {}
        times = []
        for rec in test_a:
            cid = rec["case_id"]
            d = hitl.decide(fitted, cid, rec["risk"], False, "finqa-gateA-v1")
            if d["action"] == "escalate":
                out = archived_t2[cid]["bge_dense"]["outcome"]
                ms = archived_t2[cid]["structured"]["ms"] + archived_t2[cid]["bge_dense"]["ms"]
            else:
                out = archived_t2[cid]["structured"]["outcome"]
                ms = archived_t2[cid]["structured"]["ms"]
            routed_map[cid] = dict(group_id=rec["group_id"], outcome=out)
            times.append(ms)
        times.sort()
        t1_test_map = {rec["case_id"]: dict(group_id=rec["group_id"],
                                            outcome=archived_t2[rec["case_id"]]["structured"]["outcome"])
                       for rec in test_a}
        gate_a_results.append(dict(
            capacity=cap,
            fitted=compact_fit(fitted),
            report=rep,
            routed_recall=mean(v["outcome"] for v in routed_map.values()),
            routed_p50_ms=median(times),
            routed_p95_ms=times[math.ceil(.95 * len(times)) - 1],
            vs_structured=compare_maps(t1_test_map, routed_map),
        ))

    gate_b_results = []
    for cap in (0.20, 0.35, 0.50):
        fitted = hitl.fit(fit_b, policy_version="finqa-gateB-v1", max_escaped_error=None,
                          capacity=cap, strategy="min_cost", review_cost=1.0, error_cost=6.0)
        rep = hitl.report(fitted, test_b)
        gate_b_results.append(dict(capacity=cap, fitted=compact_fit(fitted), report=rep))

    test_t1_recall = mean(archived_t2[rec["case_id"]]["structured"]["outcome"] for rec in test_a)
    test_bge_recall = mean(archived_t2[rec["case_id"]]["bge_dense"]["outcome"] for rec in test_a)
    test_hyb_base_err = mean(rec["is_error"] for rec in test_b)

    return dict(
        n_cases=len(rows),
        n_groups=len(tickers),
        fit_companies=sorted(fit_tickers),
        test_companies=sorted(test_tickers),
        n_fit_cases=len(fit_a),
        n_test_cases=len(test_a),
        metrics={"structured": summarize_arm(struct_map), "slot": summarize_arm(slot_map)},
        slot_vs_structured=compare_maps(struct_map, slot_map),
        cross_domain_shift=shift_report,
        test_t1_recall=test_t1_recall,
        test_bge_recall=test_bge_recall,
        test_hyb_base_err=test_hyb_base_err,
        gate_a=gate_a_results,
        gate_b=gate_b_results,
    )


def main():
    load_spec("contract.json")
    dev_summary, dev_gate_a_fit = eval_dev()
    finqa_summary = eval_finqa(dev_gate_a_fit)
    summary = dict(
        retrieval_lab_rev=git_rev("../retrieval-lab"),
        eval_skill_rev=git_rev("../eval-skill"),
        dev=dev_summary,
        finqa=finqa_summary,
    )
    Path("results/router_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({
        "dev_slot_r5": dev_summary["metrics"]["slot"]["outcome"],
        "dev_slot_complete": dev_summary["metrics"]["slot"]["complete"],
        "dev_slot_p95": dev_summary["metrics"]["slot"]["p95"],
        "finqa_slot_delta": finqa_summary["slot_vs_structured"]["delta"],
        "shift_review_load": finqa_summary["cross_domain_shift"]["metrics"]["review_load"],
    }, indent=2))


if __name__ == "__main__":
    main()
