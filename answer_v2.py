"""Freeze evidence packets separately from the CPU-intensive model replay."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

from answer_cases import ROOT, dev_cases, fresh_cases, read_lines
from answer_eval import BUDGET, SCHEMA, call, coverage, expected, score_response, tokens
from excerpts import excerpt_candidates, pack_excerpts

TOKENIZER = ROOT / "qwen3-tokenizer.json"
TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
CHECKPOINT_SHA = "e0ba675d86ab277c61701c6793659b2ae801d95e3be791464c321e6fbf613be2"
SCHEMA_V2 = {
    **SCHEMA, "required": ["w", "a", "c"],
    "properties": {
        "w": {"type": "string", "maxLength": 36},
        "a": {"type": "string", "pattern": r"^(MISSING_EVIDENCE|[-+]?[0-9][0-9,]*(\.[0-9]+)?%?)$"},
        "c": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 99},
              "maxItems": 4},
    },
}
PROTOCOL = "v2-qwen3-4b-row-packets-numeric"


def packet_digest(context):
    return hashlib.sha256(context.encode()).hexdigest()


def prepare():
    from tokenizers import Tokenizer

    if hashlib.sha256(TOKENIZER.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Unexpected Qwen3 tokenizer checksum")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    paths = (("dev", dev_cases), ("fresh", fresh_cases))
    for name, source in paths:
        old = {row["case_id"]: row for row in read_lines(f"results/answer_{name}.jsonl")}
        records = []
        for case in source():
            row = old[case["case_id"]]
            pages = row["15"]["candidate_units"]
            assert pages[:5] == row["5"]["candidate_units"]
            start = perf_counter()
            choices = excerpt_candidates(case["question"], case["units"], pages)
            window_ms = 1000 * (perf_counter()-start)
            record = {key: value for key, value in case.items() if key != "units"}
            record.update(protocol=PROTOCOL, route=row["route"], risk=row["risk"],
                          route_ms=row["route_ms"], window_ms=window_ms, target=sorted(expected(case)))
            for k in ("5", "15"):
                start = perf_counter()
                packet, context, size = pack_excerpts(choices, row[k]["candidate_units"], pages[:5], count, BUDGET)
                pack_ms = 1000 * (perf_counter() - start)
                record[k] = dict(candidate_units=row[k]["candidate_units"], context=context,
                                 context_sha256=packet_digest(context), evidence_tokens=size,
                                 packed_gold=sorted(coverage(case, packet)), excerpts=packet,
                                 candidate_gold=row[k]["candidate_gold"], pack_ms=pack_ms)
            record["has_control"] = "control" in row
            records.append(record)
        assert set(old) == {r["case_id"] for r in records}
        path = ROOT / f"answer_v2_{name}_packets.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        print(f"Prepared {len(records)} {name} pairs", flush=True)


def generate(question, context, *, timeout=240):
    prompt = (
        "<|im_start|>system\n"
        "Use only the labeled filing excerpts. Match the metric, year, and units. "
        "For a computed value write the numeric expression in w before giving the answer. "
        "Return JSON with w as the expression or a short source value, a as only a number "
        "in the requested units (include % for a percentage), and c as only the supporting "
        "excerpt IDs. If a required input is missing, return "
        '{"w":"","a":"MISSING_EVIDENCE","c":[]}.'
        "<|im_end|>\n<|im_start|>user\n"
        f"Question: {question}\n\nExcerpts:\n{context}<|im_end|>\n<|im_start|>assistant\n"
    )
    start = perf_counter()
    response = call("completion", {"prompt": prompt, "json_schema": SCHEMA_V2, "temperature": 0,
                                   "n_predict": 64, "cache_prompt": True, "seed": 42},
                    timeout=timeout)
    elapsed = 1000 * (perf_counter()-start)
    raw = response["content"]
    try:
        answer = json.loads(raw)
    except ValueError:
        answer = {}
    return answer, raw, elapsed, response.get("timings", {})


def evaluate(case, packet, completions):
    context = packet["context"]
    count = tokens(context)
    if count > BUDGET or count != packet["evidence_tokens"]:
        raise ValueError(f"Serve and pack tokenizers disagree for {case['case_id']}: {count}")
    reused = context in completions
    if not reused:
        completions[context] = generate(case["question"], context)
    answer, raw, elapsed, timings = completions[context]
    excerpts = packet["excerpts"]
    scores = score_response(case, excerpts, answer)
    safe_packet = {k: v for k, v in packet.items() if k not in {"context", "excerpts"}}
    return dict(safe_packet, excerpt_ids={e["id"]: e["page"] for e in excerpts},
                raw=raw, **scores, generation_ms=elapsed, timings=timings,
                reused_identical_prompt=reused)


def run(name):
    rows = read_lines(ROOT / f"answer_v2_{name}_packets.jsonl")
    if any(row["protocol"] != PROTOCOL for row in rows):
        raise ValueError("Regenerate packets for this protocol")
    output = Path(f"results/answer_v2_{name}.jsonl")
    prior = read_lines(output) if output.exists() else []
    if any(r["protocol"] != PROTOCOL or r["model_sha256"] != CHECKPOINT_SHA for r in prior):
        raise ValueError("Archive an incompatible run before resuming")
    done = {r["case_id"] for r in prior}
    for i, case in enumerate(rows):
        if case["case_id"] in done:
            continue
        record = {k: case[k] for k in ("case_id", "group_id", "protocol", "target", "route",
                                       "risk", "route_ms", "window_ms")}
        record["model_sha256"] = CHECKPOINT_SHA
        completions = {}
        for k in (("5", "15") if i % 2 == 0 else ("15", "5")):
            record[k] = evaluate(case, case[k], completions)
        if case["has_control"]:
            blank = dict(context="", context_sha256=packet_digest(""), evidence_tokens=0,
                         excerpts=[], candidate_units=[], candidate_gold=[], packed_gold=[], pack_ms=0)
            record["control"] = evaluate(case, blank, completions)
        with output.open("a") as stream:
            print(json.dumps(record), file=stream)
        print(f"{name} {i+1}/{len(rows)} {case['case_id']}", flush=True)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode == "prepare":
        prepare()
    elif mode in ("fresh", "dev"):
        run(mode)
    else:
        raise SystemExit("Expected prepare, fresh, or dev")
