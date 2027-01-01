"""Evaluate a low-confidence note fallback after an unchanged lexical answer."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter, sleep

from answer_period import check_answer_year
from answer_cases import ROOT, read_lines
from answer_eval import number
from answer_v2 import CHECKPOINT_SHA, TOKENIZER, TOKENIZER_SHA, generate as local_generate, packet_digest
from answer_v2_hosted import call_hosted
from case_study_eval import dollar_estimate, request, score
from excerpts import excerpt_candidates, pack_excerpts
from grade import grade
from graph import graph_answer_fallback
from retrieval import pages as pdf_pages
from router import compute_risk, extract_signals, search_slot_reserved
from structured import FieldBM25

ROOT_DIR = Path("data/graph_fallback")
POLICY_PATH = Path("graph_fallback_policy.json")
SUITE_PATH = Path("graph_fallback_cases.json")
URL = "https://api.groq.com/openai/v1/chat/completions"
LOCAL_MODEL = "Qwen3-4B-Instruct-2507-Q4_0"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def usable(answer, excerpts):
    """Runtime check that uses neither the annotated value nor the expected citations."""
    if not isinstance(answer, dict):
        return False
    ids = answer.get("c", [])
    known = {e["id"] for e in excerpts}
    value = answer.get("a")
    return bool(
        isinstance(value, str) and number(value) is not None
        and isinstance(ids, list) and ids
        and all(type(i) is int and i in known for i in ids)
        and len(ids) == len(set(ids))
    )


def prepare(root, suite):
    filings = {}
    for issuer, source in suite["sources"].items():
        pdf = root / f"{issuer}.pdf"
        if digest(pdf) != source["sha256"]:
            raise ValueError(f"Unexpected source revision for {issuer}")
        start = perf_counter()
        units = pdf_pages(pdf)
        index = FieldBM25(units)
        filings[issuer] = (units, index, 1000 * (perf_counter() - start))
    # Verify that each label appears on its source page before any model call.
    for case in suite["cases"]:
        units, _, _ = filings[case["group_id"]]
        source = [dict(id=1, page=int(page), text=units[int(page)]) for page in case["anchors"]]
        if not score(case, source, "{}")["complete_evidence"]:
            raise ValueError(f"Unmatched source anchor in {case['case_id']}")
    return filings


def compare(case, filing, policy, token_count, generate):
    units, index, ingest_ms = filing
    q = case["question"]
    gold = sorted(map(int, case["anchors"]))

    def pack(ranking):
        choices = excerpt_candidates(q, units, ranking)
        excerpt, text, size = pack_excerpts(
            choices, ranking, ranking, token_count, policy["evidence_tokens"]
        )
        return excerpt, text, size

    def run(text):
        if not text:
            return {}, "", dict(generation_ms=0, list_price_usd=0, calls=0,
                                input_tokens=0, output_tokens=0, cached_tokens=0)
        parsed, raw, elapsed, inp, out, cached, served = generate(q, text)
        if served != policy["model"]:
            raise ValueError(f"Unexpected model {served}")
        return parsed, raw, dict(generation_ms=elapsed, calls=1,
                                 list_price_usd=dollar_estimate(policy["provider"], inp, out, cached),
                                 input_tokens=inp, output_tokens=out, cached_tokens=cached)

    def result(ranking, packet, text, size, raw, timing, local_ms):
        ranked = grade(ranking, gold, len(units))
        return dict(pages=ranking, recall=ranked["outcome"], context_sha256=packet_digest(text),
                    excerpt_ids={e["id"]: e["page"] for e in packet},
                    evidence_tokens=size, raw=raw, local_ms=local_ms,
                    latency_ms=local_ms + timing["generation_ms"], **timing,
                    **score(case, packet, raw))

    start = perf_counter()
    baseline_pages = [p for p, _ in search_slot_reserved(index, q, k=policy["lexical_depth"])]
    packet, context, size = pack(baseline_pages)
    lexical_ms = 1000 * (perf_counter() - start)
    answer, raw, time_base = run(context)
    baseline = result(baseline_pages, packet, context, size, raw, time_base, lexical_ms)

    start = perf_counter()
    period_check = policy.get("verify_answer_year", False)
    period = check_answer_year(q, answer, packet, units) if period_check else None
    period_check_ms = 1000 * (perf_counter() - start) if period_check else 0.0
    wrong_year = period is not None and period["status"] == "mismatch"
    risk = compute_risk(extract_signals(q, index, baseline_pages), policy["risk_weights"])
    expanded, reason, hops = graph_answer_fallback(
        units, baseline_pages, q, risk=risk, answer_usable=usable(answer, packet) and not wrong_year,
        threshold=policy["risk_threshold"], min_terms=policy["min_hop_terms"],
    )
    if wrong_year:
        reason = "answer_year_mismatch"
    alternate = pack(expanded) if expanded != baseline_pages else (packet, context, size)
    graph_ms = 1000 * (perf_counter() - start)
    other_packet, other_text, other_size = alternate
    retried = other_text != context and bool(other_text)
    graph_answer = None
    if retried:
        other_answer, other_raw, other_time = run(other_text)
        graph_answer = result(expanded, other_packet, other_text, other_size, other_raw,
                              other_time, graph_ms)
        use_graph = usable(other_answer, other_packet)
        if period_check and use_graph:
            retry_period = check_answer_year(q, other_answer, other_packet, units)
            graph_answer["answer_period"] = retry_period
            retry_status = retry_period["status"]
            use_graph = retry_status == "matches" if wrong_year else retry_status != "mismatch"
    else:
        other_time = {key: 0 for key in time_base}
        use_graph = False
    if wrong_year and not use_graph:
        withheld = json.dumps({"a": "MISSING_EVIDENCE", "c": []})
        final = result(baseline_pages, packet, context, size, withheld, time_base, lexical_ms)
    else:
        final = dict(graph_answer if use_graph else baseline)
    final.update({key: time_base[key] + other_time[key] for key in time_base})
    final["local_ms"] = lexical_ms + graph_ms
    final["latency_ms"] = final["local_ms"] + final["generation_ms"]
    return dict(case_id=case["case_id"], group_id=case["group_id"], kind=case["kind"],
                gold_pages=gold, reference=case["answer"], ingest_ms=ingest_ms,
                risk=risk, route_reason=reason, hops=hops, graph_pages=expanded,
                graph_local_ms=graph_ms, retried=retried, graph_selected=use_graph,
                answer_period=period, period_check_ms=period_check_ms, year_withheld=wrong_year and not use_graph,
                lexical=baseline, retry=graph_answer, routed=final)


def report(rows):
    print(f'{len(rows)} questions across {len({r["group_id"] for r in rows})} issuers.\n')
    print("| Arm | Supported correct | Numeric correct | Abstained | Wrong numeric | Recall@5 | Model calls | List USD | p50 s | p95 s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in ("lexical", "routed"):
        arm = [r[name] for r in rows]
        times = sorted(r["latency_ms"]/1000 for r in arm)
        wrong = sum(not (r["numeric_correct"] or r["abstained"] or r["invalid"]) for r in arm)
        p95 = times[(95*len(times)+99)//100 - 1]
        print(f'| {name} | {sum(r["outcome"] for r in arm)}/{len(arm)} | '
              f'{sum(r["numeric_correct"] for r in arm)}/{len(arm)} | '
              f'{sum(r["abstained"] for r in arm)} | {wrong} | {100*mean(r["recall"] for r in arm):.2f}% | '
              f'{sum(r["calls"] for r in arm)} | ${sum(r["list_price_usd"] for r in arm):.5f} | '
              f'{median(times):.2f} | {p95:.2f} |')
    deltas = [r["routed"]["outcome"] - r["lexical"]["outcome"] for r in rows]
    print(f'\nEscalated for graph search: {sum(r["route_reason"] != "below_threshold" for r in rows)}. '
          f'Retried: {sum(r["retried"] for r in rows)}. Selected: {sum(r["graph_selected"] for r in rows)}.')
    print(f'Supported answer wins / ties / losses: {deltas.count(1)} / {deltas.count(0)} / {deltas.count(-1)}.\n')
    print("| Arm | Input tokens | Output tokens | Median local work (ms) |")
    print("|---|---:|---:|---:|")
    for name in ("lexical", "routed"):
        print(f'| {name} | {sum(r[name]["input_tokens"] for r in rows):,} | '
              f'{sum(r[name]["output_tokens"] for r in rows):,} | '
              f'{median(r[name]["local_ms"] for r in rows):.2f} |')
    print()
    print('| Question | Route | Hop pages | Retried | Lexical answer | Routed answer |')
    print('|---|---|---|---|---|---|')

    def value(arm):
        try:
            parsed = json.loads(arm["raw"])
        except (TypeError, ValueError):
            return "—"
        return parsed.get("a", "—") if isinstance(parsed, dict) else "—"

    for r in rows:
        print(f'| {r["case_id"]} | {r["route_reason"]} | {r["hops"]} | '
              f'{r["retried"]} | {value(r["lexical"])} | {value(r["routed"])} |')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "replay", "repack", "report"))
    parser.add_argument("--provider", choices=("groq", "local"), default="groq")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--policy", type=Path, default=POLICY_PATH)
    parser.add_argument("--baseline-trace", type=Path)
    parser.add_argument("--delay", type=float, default=4.0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    output = args.output or Path(f"results/graph_fallback_{args.provider}.jsonl")
    policy = json.loads(args.policy.read_text())
    if args.provider == "local":
        policy["model"] = LOCAL_MODEL
    policy["provider"] = args.provider
    suite = json.loads(SUITE_PATH.read_text())
    prior = read_lines(output) if output.exists() else []
    signature = dict(policy_sha256=digest(args.policy), suite_sha256=digest(SUITE_PATH),
                     model=policy["model"], workers=args.workers)
    if args.baseline_trace:
        signature["baseline_trace_sha256"] = digest(args.baseline_trace)
    if args.mode in {"replay", "repack"} and (not args.baseline_trace or not args.output):
        parser.error("Replay and repack require --baseline-trace and a separate --output")
    if args.baseline_trace and output.resolve() == args.baseline_trace.resolve():
        parser.error("Output must be separate from the archived trace")
    if any(r["manifest"] != signature for r in prior):
        raise ValueError("Archive the previous run before changing the frozen inputs")
    done = {r["case_id"] for r in prior}
    if args.mode == "report":
        if done != {case["case_id"] for case in suite["cases"]} or len(done) != len(prior):
            raise ValueError("Report requires one completed record for every case")
        by_case = {r["case_id"]: r for r in prior}
        report([by_case[case["case_id"]] for case in suite["cases"]])
        return
    from tokenizers import Tokenizer

    if digest(TOKENIZER) != TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer revision")
    tok = Tokenizer.from_file(str(TOKENIZER))
    archive = {}
    if args.mode in {"replay", "repack"}:
        archive = {row["case_id"]: row for row in read_lines(args.baseline_trace)}
        if set(archive) != {case["case_id"] for case in suite["cases"]}:
            raise ValueError("Replay requires one archived row for each case")
        if any(row["manifest"]["model"] != policy["model"] for row in archive.values()):
            raise ValueError("Archived model disagrees with --provider")
    if args.mode != "replay" and args.provider == "local":
        props = request("http://127.0.0.1:18129/props")
        checkpoint = ROOT / "qwen3-4b-q4_0.gguf"
        if Path(props["model_path"]).resolve() != checkpoint.resolve() or digest(checkpoint) != CHECKPOINT_SHA:
            raise ValueError("Local server is serving the wrong checkpoint")

        def generate(question, context):
            parsed, raw, elapsed, usage = local_generate(question, context, timeout=900)
            return parsed, raw, elapsed, usage.get("prompt_n", 0), usage.get("predicted_n", 0), 0, LOCAL_MODEL
    elif args.mode != "replay":
        key = args.key_file.read_text().strip() if args.key_file else os.environ.get("GROQ_API_KEY")
        if not key:
            parser.error("Provide GROQ_API_KEY or a key file")

        def generate(question, context):
            result = call_hosted("groq", URL, key, question, context)
            sleep(args.delay)
            return result
    filings = prepare(ROOT_DIR, suite)

    def evaluate(case):
        fresh_calls = 0

        def replay(question, context):
            nonlocal fresh_calls
            prior_row = archive[case["case_id"]]
            for arm in (prior_row["lexical"], prior_row["retry"]):
                if arm and arm["context_sha256"] == packet_digest(context):
                    raw = arm["raw"]
                    try:
                        parsed = json.loads(raw)
                    except ValueError:
                        parsed = {}
                    return (parsed, raw, arm["generation_ms"], arm["input_tokens"],
                            arm["output_tokens"], arm["cached_tokens"], policy["model"])
            if args.mode == "repack":
                fresh_calls += 1
                return generate(question, context)
            raise ValueError(f"Replay has no saved completion for {case['case_id']} on the new packet")

        result = compare(case, filings[case["group_id"]], policy,
                         lambda t: len(tok.encode(t, add_special_tokens=False).ids),
                         replay if archive else generate)
        if archive:
            original = archive[case["case_id"]]["lexical"]
            result["lexical_packet_changed"] = result["lexical"]["context_sha256"] != original["context_sha256"]
            result["fresh_generation_calls"] = fresh_calls
            if args.mode == "replay" or not result["lexical_packet_changed"]:
                keys = ("pages", "context_sha256", "raw", "outcome")
            else:
                keys = ("pages",)
            if any(result["lexical"][key] != original[key] for key in keys):
                raise ValueError(f"Archived lexical result changed for {case['case_id']}")
        return result

    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(evaluate, case): case["case_id"]
                for case in suite["cases"] if case["case_id"] not in done}
        for job in as_completed(jobs):
            try:
                row = job.result()
            except Exception as exc:
                errors.append((jobs[job], exc))
                print(f"{jobs[job]} failed: {type(exc).__name__}", flush=True)
                continue
            with output.open("a") as stream:
                print(json.dumps(dict(row, manifest=signature)), file=stream)
            print(row["case_id"], row["route_reason"], "retry" if row["retried"] else "reuse", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} cases failed. Rerun with the same options to resume.") from errors[0][1]


if __name__ == "__main__":
    main()
