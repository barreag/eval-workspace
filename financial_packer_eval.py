"""Compare two pinned excerpt packers before tuning the answer model."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import median
from time import perf_counter, sleep

import answer_v2
from answer_cases import ROOT, read_lines
from answer_v2_hosted import call_hosted
from case_study_eval import GROQ_MODEL, dollar_estimate, request
from dspy_financial_holdout import MANIFEST, digest, financial_holdout_inputs, grade_holdout, prepare_packet

RETRIEVAL = Path("../retrieval-lab")
PACKERS = {
    "previous": "320b808fae990c97dd2b1e957508d16fef9a9429",
    "corrected": "b1558cab62925c7d5a950976ed76949a1aae0426",
}
LOCAL_MODEL = "Qwen3-4B-Instruct-2507-Q4_0"
URL = "https://api.groq.com/openai/v1/chat/completions"
FORMAT = " Include the % sign if the requested answer is a percentage."
PREPARED = Path("data/dspy_holdout/paired_packer_packets.jsonl")


def load_packer(name, revision):
    source = subprocess.check_output(["git", "-C", str(RETRIEVAL), "show", f"{revision}:excerpts.py"])
    sha = hashlib.sha256(source).hexdigest()
    folder = PREPARED.parent / "pinned_packers"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_{sha}.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location(f"frozen_packer_{name}_{sha}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, sha


def append(path, row):
    with path.open("a") as stream:
        print(json.dumps(row, ensure_ascii=False), file=stream)


def prepare():
    modules = {name: load_packer(name, sha) for name, sha in PACKERS.items()}
    hashes = {name: sha for name, (_, sha) in modules.items()}
    signature = dict(manifest_sha256=digest(MANIFEST), packers=PACKERS, packer_content_sha256=hashes)
    rows = []
    for case, units, ranking, count in financial_holdout_inputs():
        packets = {}
        for name, (packer, _) in modules.items():
            start = perf_counter()
            packet = prepare_packet(case, units, ranking, count, packer)
            packet["packing_ms"] = 1000 * (perf_counter() - start)
            packets[name] = packet
        rows.append(dict(case=case, ranked_pages=ranking, packets=packets, manifest=signature))
    pending = PREPARED.with_suffix(".tmp")
    pending.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    pending.replace(PREPARED)
    both = sum(row["packets"]["previous"]["context_sha256"] ==
               row["packets"]["corrected"]["context_sha256"] for row in rows)
    print(f"Prepared {len(rows)} paired cases. {len(rows)-both} packets differ. "
          f"{2*len(rows)-both} distinct completions are required.", flush=True)


def run(provider, key_file, output, delay, workers):
    rows = read_lines(PREPARED)
    if len(rows) != len({row["case"]["case_id"] for row in rows}) or not rows:
        raise ValueError("Missing or duplicate prepared cases")
    model = GROQ_MODEL if provider == "groq" else LOCAL_MODEL
    signature = dict(prepared_sha256=digest(PREPARED), manifest_sha256=digest(MANIFEST),
                     grader_sha256=digest(Path("dspy_financial_holdout.py")),
                     financial_citations_sha256=digest(Path("financial_citations.py")),
                     provider=provider, model=model)
    if any(row["manifest"]["manifest_sha256"] != signature["manifest_sha256"]
           or row["manifest"]["packers"] != PACKERS for row in rows):
        raise ValueError("Prepared comparison uses another manifest or packer")
    calls_path = output.with_suffix(".calls.jsonl")
    prior = read_lines(output) if output.exists() else []
    prior_calls = read_lines(calls_path) if calls_path.exists() else []
    if any(row["manifest"] != signature for row in [*prior, *prior_calls]):
        raise ValueError("Use a new results path when changing providers or frozen inputs")
    done = {row["case_id"] for row in prior}
    cache = {(row["case_id"], row["context_sha256"]): row for row in prior_calls}
    if provider == "groq":
        key = key_file.read_text().strip() if key_file else os.environ.get("GROQ_API_KEY")
        if not key:
            raise ValueError("Provide GROQ_API_KEY or --key-file")

        def generate(question, context):
            response = call_hosted("groq", URL, key, question, context, max_retry_after=90)
            return response
    else:
        props = request("http://127.0.0.1:18129/props")
        checkpoint = ROOT / "qwen3-4b-q4_0.gguf"
        if Path(props["model_path"]).resolve() != checkpoint.resolve() or digest(checkpoint) != answer_v2.CHECKPOINT_SHA:
            raise ValueError("Local server is serving the wrong checkpoint")

        def generate(question, context):
            parsed, raw, elapsed, usage = answer_v2.generate(question, context, timeout=900)
            return parsed, raw, elapsed, usage.get("prompt_n", 0), usage.get("predicted_n", 0), 0, LOCAL_MODEL

    def evaluate(i, row):
        case = row["case"]
        cid = case["case_id"]
        partial = []
        arms = {}
        names = tuple(PACKERS)
        if i % 2:
            names = names[::-1]
        for name in names:
            packet = row["packets"][name]
            context_id = packet["context_sha256"]
            tag = (cid, context_id)
            if tag not in cache:
                parsed, raw, ms, inp, out, cached, served = generate(
                    case["question"] + FORMAT, packet["context"]
                )
                if served != model:
                    raise ValueError(f"Unexpected served model {served}")
                trace = dict(case_id=cid, context_sha256=context_id, raw=raw, generation_ms=ms,
                             input_tokens=inp, output_tokens=out, cached_tokens=cached, manifest=signature,
                             list_price_usd=dollar_estimate(provider, inp, out, cached))
                cache[tag] = trace
                partial.append(trace)
                if provider == "groq":
                    append(calls_path, trace)
                    sleep(delay)
            trace = cache[tag]
            try:
                parsed = json.loads(trace["raw"])
            except (TypeError, ValueError):
                parsed = {}
            if not isinstance(parsed, dict):
                parsed = {}
            graded = grade_holdout(case, packet["excerpts"], parsed)
            arms[name] = {
                **{k: trace[k] for k in ("raw", "generation_ms", "input_tokens", "output_tokens",
                                        "cached_tokens", "list_price_usd", "context_sha256")},
                **{k: packet[k] for k in ("packed_anchor_complete", "packed_complete", "packing_ms", "evidence_tokens")},
                "answer": parsed.get("a", ""), "citations": parsed.get("c", []),
                "cited_pages": [e["page"] for e in packet["excerpts"] if e["id"] in (parsed.get("c") or [])]
                if isinstance(parsed.get("c"), list) else [],
                **graded,
            }
        return dict(case_id=cid, group_id=case["group_id"], kind=case["kind"], reference=case["answer"],
                    ranked_pages=row["ranked_pages"], model=model, manifest=signature, **arms), partial

    tasks = [(i, row) for i, row in enumerate(rows) if row["case"]["case_id"] not in done]
    if provider == "groq":
        for i, row in tasks:
            pair, _ = evaluate(i, row)
            append(output, pair)
            print(f'{pair["case_id"]} scored', flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(evaluate, i, row) for i, row in tasks]
            for job in as_completed(jobs):
                pair, partial = job.result()
                for trace in partial:
                    append(calls_path, trace)
                append(output, pair)
                print(f'{pair["case_id"]} scored', flush=True)


def metric(arm):
    return bool(arm["answer"]) and not (arm["numeric_correct"] or arm["abstained"] or arm["invalid"])


def report(output):
    rows = read_lines(output)
    cases = json.loads(MANIFEST.read_text())["cases"]
    ids = {r["case_id"] for r in rows}
    if ids != {case["case_id"] for case in cases} or len(rows) != len(ids):
        raise ValueError("Report requires one paired result per frozen case")
    prior = read_lines(output.with_suffix(".calls.jsonl"))
    manifests = {json.dumps(row["manifest"], sort_keys=True) for row in [*rows, *prior]}
    if len(manifests) != 1:
        raise ValueError("Results mix incompatible manifests or providers")
    total = len(rows)
    changed = sum(r["previous"]["context_sha256"] != r["corrected"]["context_sha256"] for r in rows)
    expected_calls = {(r["case_id"], r[arm]["context_sha256"]) for r in rows for arm in PACKERS}
    actual_calls = {(call["case_id"], call["context_sha256"]) for call in prior}
    if actual_calls != expected_calls or len(actual_calls) != len(prior):
        raise ValueError("Call trace does not match the paired packets")
    if any(r["previous"]["context_sha256"] == r["corrected"]["context_sha256"]
           and r["previous"]["raw"] != r["corrected"]["raw"] for r in rows):
        raise ValueError("An identical packet received two different answers")
    print(f'{total} questions, {len({r["group_id"] for r in rows})} issuers, {changed} changed packets. '
          f'Model `{rows[0]["model"]}`.\n')
    print("| Packer | All anchors packed | All signed cells packed | Supported correct | Numeric correct | Wrong numeric | Abstained | Invalid | Inference p50 s | Inference p95 s | List USD |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in PACKERS:
        a = [r[arm] for r in rows]
        latency = sorted(r["generation_ms"] / 1000 for r in a)
        p95 = latency[(95 * total + 99) // 100 - 1]
        counts = [sum(r[k] for r in a) for k in ("packed_anchor_complete", "packed_complete",
                                                 "outcome", "numeric_correct")]
        print(f'| {arm} | ' + ' | '.join(f"{count}/{total}" for count in counts) + f' | '
              f'{sum(map(metric, a))} | {sum(r["abstained"] for r in a)} | {sum(r["invalid"] for r in a)} | '
              f'{median(latency):.2f} | {p95:.2f} | ${sum(r["list_price_usd"] for r in a):.5f} |')
    print(f'\nActual model requests after deduplication: {len(prior)}. List-price equivalent: '
          f'${sum(r["list_price_usd"] for r in prior):.5f}.\n')
    flips = Counter(r["corrected"]["outcome"] - r["previous"]["outcome"] for r in rows)
    print(f'Supported answer wins / ties / losses: {flips[1]} / {flips[0]} / {flips[-1]}.\n')
    print("| Issuer | Previous supported | Corrected supported | Changed packets |")
    print("|---|---:|---:|---:|")
    for issuer in sorted({r["group_id"] for r in rows}):
        subset = [r for r in rows if r["group_id"] == issuer]
        print(f'| {issuer} | {sum(r["previous"]["outcome"] for r in subset)}/{len(subset)} | '
              f'{sum(r["corrected"]["outcome"] for r in subset)}/{len(subset)} | '
              f'{sum(r["previous"]["context_sha256"] != r["corrected"]["context_sha256"] for r in subset)} |')
    changed_rows = [r for r in rows if r["previous"]["context_sha256"] != r["corrected"]["context_sha256"]]
    if not changed_rows:
        return
    print("\n| Case with a changed packet | Previous answer | Corrected answer | Reference | Previous → corrected supported |")
    print("|---|---|---|---|---:|")
    for r in sorted(changed_rows, key=lambda row: row["case_id"]):
        old, new = r["previous"], r["corrected"]
        print(f'| {r["case_id"]} | {old["answer"] or "—"} | {new["answer"] or "—"} | {r["reference"]} | '
              f'{old["outcome"]} → {new["outcome"]} |')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "report"))
    parser.add_argument("--provider", choices=("groq", "local"), default="groq")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--delay", type=float, default=6.0)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    output = args.output or Path(f"results/financial_packer_{args.provider}.jsonl")
    if args.mode == "prepare":
        prepare()
    elif args.mode == "run":
        run(args.provider, args.key_file, output, args.delay, args.workers)
    else:
        report(output)


if __name__ == "__main__":
    main()
