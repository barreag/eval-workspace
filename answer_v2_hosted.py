"""Replay the frozen top-5 vs. top-15 row-aware packets against a hosted provider."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter, sleep

from answer_cases import ROOT, read_lines
from answer_eval import score_response
from answer_v2 import PROTOCOL, packet_digest
from case_study_eval import (
    GROQ_MODEL,
    OPENAI_MODEL,
    dollar_estimate,
    extract,
    hosted_request,
    request_body,
)

GROQ_DELAY_SECONDS = 9


def call_hosted(provider, url, key, question, context, *, max_retry_after=None):
    payload = request_body(provider, question, context)
    start = perf_counter()
    try:
        response = hosted_request(url, payload, key, retry=True, max_retry_after=max_retry_after)
    except RuntimeError as exc:
        if "json_validate_failed" in str(exc):
            elapsed = 1000 * (perf_counter() - start)
            return {}, "", elapsed, 0, 0, 0, payload["model"]
        raise
    elapsed = 1000 * (perf_counter() - start)
    raw, inp, out, cached = extract(provider, response)
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        parsed = {}
    if not isinstance(parsed, dict) or not isinstance(parsed.get("a"), str):
        parsed = {}
    served = response.get("model", payload["model"])
    return parsed, raw, elapsed, inp, out, cached, served


def evaluate_packet(provider, url, key, case, packet, completions, delay):
    context = packet["context"]
    reused = context in completions
    if not reused:
        completions[context] = call_hosted(provider, url, key, case["question"], context)
        if delay:
            sleep(delay)
    parsed, raw, elapsed, inp, out, cached, served = completions[context]
    excerpts = packet["excerpts"]
    scores = score_response(case, excerpts, parsed)
    return dict(
        candidate_units=packet["candidate_units"],
        context_sha256=packet["context_sha256"],
        evidence_tokens=packet["evidence_tokens"],
        packed_gold=packet["packed_gold"],
        candidate_gold=packet["candidate_gold"],
        pack_ms=packet["pack_ms"],
        excerpt_ids={str(e["id"]): e["page"] for e in excerpts},
        raw=raw,
        **scores,
        generation_ms=elapsed,
        input_tokens=inp,
        output_tokens=out,
        cached_tokens=cached,
        list_price_usd=dollar_estimate(provider, inp, out, cached),
        reused_identical_prompt=reused,
    ), served


def run(cohort, provider, key_file):
    model = OPENAI_MODEL if provider == "openai" else GROQ_MODEL
    env = "OPENAI_API_KEY" if provider == "openai" else "GROQ_API_KEY"
    key = Path(key_file).read_text().strip() if key_file else os.environ.get(env)
    if not key:
        raise SystemExit(f"Missing {env}. Supply the key securely via environment or --key-file.")
    url = ("https://api.openai.com/v1/responses" if provider == "openai"
           else "https://api.groq.com/openai/v1/chat/completions")
    delay = GROQ_DELAY_SECONDS if provider == "groq" else 0
    rows = read_lines(ROOT / f"answer_v2_{cohort}_packets.jsonl")
    if any(r["protocol"] != PROTOCOL for r in rows):
        raise ValueError("Packet protocol mismatch")
    output = Path(f"results/answer_v2_{cohort}_{provider}.jsonl")
    prior = read_lines(output) if output.exists() else []
    if any(r["model"] != model or r["protocol"] != PROTOCOL for r in prior):
        raise ValueError("Archive incompatible hosted results before resuming")
    done = {r["case_id"] for r in prior}
    for i, case in enumerate(rows):
        if case["case_id"] in done:
            continue
        record = {k: case[k] for k in ("case_id", "group_id", "protocol", "target", "route",
                                       "risk", "route_ms", "window_ms")}
        record.update(model=model, served_model=model, provider=provider)
        completions = {}
        served_models = set()
        for k in (("5", "15") if i % 2 == 0 else ("15", "5")):
            record[k], served = evaluate_packet(provider, url, key, case, case[k], completions, delay)
            served_models.add(served)
        if case["has_control"]:
            blank = dict(
                context="",
                context_sha256=packet_digest(""),
                evidence_tokens=0,
                excerpts=[],
                candidate_units=[],
                candidate_gold=[],
                packed_gold=[],
                pack_ms=0,
            )
            record["control"], served = evaluate_packet(provider, url, key, case, blank, completions, delay)
            served_models.add(served)
        if len(served_models) == 1:
            record["served_model"] = next(iter(served_models))
        with output.open("a") as stream:
            print(json.dumps(record), file=stream)
        print(f"{provider} {cohort} {i+1}/{len(rows)} {case['case_id']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("dev", "fresh"))
    parser.add_argument("--provider", choices=("groq", "openai"), default="groq")
    parser.add_argument("--key-file")
    args = parser.parse_args()
    run(args.cohort, args.provider, args.key_file)
