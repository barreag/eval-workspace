"""Matched evidence ablation and held-out packer comparison across answer providers."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from answer_cases import ROOT, read_lines
from answer_eval import numeric_correct
from answer_v2 import SCHEMA_V2
from case_study_cases import diagnostic, expected, heldout, make_packets, matched
from excerpts import render_packet

OPENAI_MODEL = "gpt-5.4-mini-2026-03-17"
GROQ_MODEL = "openai/gpt-oss-120b"
LOCAL_MODEL = "Qwen2.5-0.5B-Instruct-Q4_K_M"
LOCAL_SHA = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
SYSTEM = (
    "Answer the financial question only from the numbered filing excerpts. Keep the scope, year, "
    "and units in the question. Use w for a short expression or source value, a for only the "
    "numeric value, and c for all excerpt IDs needed to justify it. The first number in each "
    "excerpt label is its ID. If any required input is missing, return an empty w, "
    'a equal to "MISSING_EVIDENCE", and an empty c array.'
)
RATES = {"openai": (0.75, 0.075, 4.50), "groq": (0.33, 0.17, 0.71)}


def hosted_request(url, payload, key, retry, *, max_retry_after=None):
    """Pass the bearer header on stdin so it stays out of arguments and logs."""
    attempts = 5 if retry else 1
    with tempfile.NamedTemporaryFile() as body, tempfile.NamedTemporaryFile() as headers:
        body.write(json.dumps(payload).encode())
        body.flush()
        for i in range(attempts):
            headers.seek(0)
            headers.truncate()
            process = subprocess.run(
                ["curl", "--silent", "--show-error", "--max-time", "300",
                 "--dump-header", headers.name,
                 "--header", "@-", "--data-binary", "@" + body.name,
                 "--write-out", "\n%{http_code}", url],
                input=f"Authorization: Bearer {key}\nContent-Type: application/json\n".encode(),
                capture_output=True,
            )
            if process.returncode:
                raise RuntimeError(f"Hosted benchmark transport failed (curl {process.returncode})")
            raw, _, status = process.stdout.rpartition(b"\n")
            status = int(status)
            if status == 200:
                return json.loads(raw)
            if status in {429, 502, 503} and i+1 < attempts:
                delay = 20 * (i + 1)
                headers.seek(0)
                for line in headers.read().decode("latin1", errors="ignore").splitlines():
                    if line.lower().startswith("retry-after:"):
                        try:
                            retry_after = float(line.split(":", 1)[1].strip())
                            if max_retry_after is not None and retry_after > max_retry_after:
                                raise RuntimeError(
                                    f"Benchmark endpoint returned HTTP {status} (retry-after {retry_after:g} s)"
                                )
                            delay = min(120, max(1, retry_after))
                        except ValueError:
                            pass
                        break
                sleep(delay)
                continue
            error_type = ""
            try:
                error = json.loads(raw).get("error", {})
                code = error.get("code") or error.get("type") or ""
                if code in {"invalid_api_key", "rate_limit_exceeded", "invalid_request_error",
                            "model_not_found", "json_validate_failed", "insufficient_quota"}:
                    error_type = f" ({code})"
            except ValueError:
                pass
            raise RuntimeError(f"Benchmark endpoint returned HTTP {status}{error_type}")


def request(url, payload=None, key=None, retry=False):
    if key:
        return hosted_request(url, payload, key, retry)
    body = None if payload is None else json.dumps(payload).encode()
    try:
        with urlopen(Request(url, body, {"Content-Type": "application/json"}), timeout=900) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Local benchmark endpoint returned HTTP {exc.code}") from None


def request_body(provider, question, context):
    user = f"Question: {question}\n\nExcerpts:\n{context}"
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    if provider == "openai":
        return dict(model=OPENAI_MODEL, input=messages, store=False, max_output_tokens=768,
                    reasoning={"effort": "low"}, text={"format": {
                        "type": "json_schema", "name": "filing_answer", "strict": True, "schema": SCHEMA_V2}})
    if provider == "groq":
        return dict(model=GROQ_MODEL, messages=messages, max_completion_tokens=768, reasoning_effort="low",
                    temperature=0, response_format={"type": "json_schema", "json_schema": {
                        "name": "filing_answer", "strict": True, "schema": SCHEMA_V2}})
    prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return dict(prompt=prompt+"<|im_start|>assistant\n", json_schema=SCHEMA_V2,
                temperature=0, seed=42, n_predict=64, cache_prompt=False)


def extract(provider, response):
    if provider == "openai":
        raw = "".join(part["text"] for item in response.get("output", [])
                      if item.get("type") == "message" for part in item.get("content", [])
                      if part.get("type") == "output_text")
        usage = response.get("usage", {})
        return raw, usage.get("input_tokens", 0), usage.get("output_tokens", 0), (
            usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
    if provider == "groq":
        raw = response["choices"][0]["message"].get("content") or ""
        usage = response.get("usage", {})
        return raw, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), (
            usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    timings = response.get("timings", {})
    return response["content"], timings.get("prompt_n", 0), timings.get("predicted_n", 0), 0


def dollar_estimate(provider, inp, out, cached):
    if provider == "local":
        return 0.0
    a, b, c = RATES[provider]
    return ((inp-cached)*a + cached*b + out*c) / 1_000_000


def score(case, packet, raw):
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        parsed = {}
    if not isinstance(parsed, dict) or not isinstance(parsed.get("a"), str):
        parsed = {}
    answer = parsed.get("a", "").strip()
    cite = parsed.get("c", [])
    ids = {p["id"]: p for p in packet}
    valid = (isinstance(cite, list) and bool(cite) and all(type(i) is int and i in ids for i in cite)
             and len(cite) == len(set(cite)))
    selected = [ids[i] for i in cite] if valid else []
    supported = bool(valid and matched(case, selected) == expected(case)
                     and all(matched(case, [p]) for p in selected))
    correct = numeric_correct(answer, case["answer"])
    return dict(numeric_correct=correct, supported=supported, outcome=int(supported and correct),
                abstained=answer == "MISSING_EVIDENCE", invalid=not parsed,
                complete_evidence=matched(case, packet) == expected(case))


def prepare(cohort):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(ROOT / "qwen3-tokenizer.json"))

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    cases = list(diagnostic() if cohort == "diagnostic" else heldout())
    manifest = []
    for case in cases:
        conditions = make_packets(case, cohort, count)
        manifest.append(dict({k: v for k, v in case.items() if k != "units"}, conditions=conditions))
    (ROOT / f"case_study_{cohort}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in manifest))


def run(provider, cohort, port, key_file):
    model = {"openai": OPENAI_MODEL, "groq": GROQ_MODEL, "local": LOCAL_MODEL}[provider]
    env = "OPENAI_API_KEY" if provider == "openai" else "GROQ_API_KEY"
    key = None if provider == "local" else (Path(key_file).read_text().strip() if key_file else os.environ.get(env))
    if provider != "local" and not key:
        raise SystemExit(f"Missing {env}. Supply the key securely or run the local provider.")
    url = {"openai": "https://api.openai.com/v1/responses",
           "groq": "https://api.groq.com/openai/v1/chat/completions",
           "local": f"http://127.0.0.1:{port}/completion"}[provider]
    if provider == "local":
        props = request(f"http://127.0.0.1:{port}/props")
        path = Path(props["model_path"])
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != LOCAL_SHA:
                raise ValueError("Local server is serving the wrong model")
    rows = read_lines(ROOT / f"case_study_{cohort}.jsonl")
    path = Path(f"results/case_study_{cohort}_{provider}.jsonl")
    existing = read_lines(path) if path.exists() else []
    if any(r["model"] != model for r in existing):
        raise ValueError("Archive existing results before changing the model")
    done = {(r["case_id"], r["condition"]) for r in existing}
    for i, case in enumerate(rows):
        items = list(case["conditions"].items())
        ordered = items[i % len(items):] + items[:i % len(items)]
        for name, packet in ordered:
            if (case["case_id"], name) in done:
                continue
            context = render_packet(packet)
            question = case["question"]
            if "unit" in case:
                question += f" Give the result in {case['unit']}."
            payload = request_body(provider, question, context)
            if provider == "local":
                size = request(f"http://127.0.0.1:{port}/tokenize",
                               {"content": payload["prompt"], "add_special": False})
                if len(size["tokens"])+payload["n_predict"] > 8192:
                    raise ValueError("Raw evidence exceeds the frozen local context")
            start = perf_counter()
            response = request(url, payload, key, retry=provider != "local")
            elapsed = 1000*(perf_counter()-start)
            raw, inp, out, cached = extract(provider, response)
            record = dict(case_id=case["case_id"], group_id=case["group_id"], condition=name,
                          model=model, served_model=model if provider == "local" else response.get("model", model),
                          input_tokens=inp, output_tokens=out, cached_tokens=cached,
                          list_price_usd=dollar_estimate(provider, inp, out, cached), latency_ms=elapsed,
                          input_sha256=hashlib.sha256(context.encode()).hexdigest(), raw=raw,
                          **score(case, packet, raw))
            with path.open("a") as stream:
                print(json.dumps(record), file=stream)
            print(f"{provider} {case['case_id']} {name}", flush=True)
            if provider == "groq":
                sleep(8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("diagnostic", "heldout"))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--provider", choices=("local", "openai", "groq"), default="local")
    parser.add_argument("--port", type=int, default=18131)
    parser.add_argument("--key-file")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.cohort)
    else:
        run(args.provider, args.cohort, args.port, args.key_file)
