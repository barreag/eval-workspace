"""Compare cited financial answers and optimize only extraction instructions with DSPy."""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from time import perf_counter, sleep

from answer_cases import FINBENCH_TICKERS, ROOT, checked, read_lines
from answer_eval import coverage, number, score_response
from answer_v2 import packet_digest
from case_study_eval import GROQ_MODEL, dollar_estimate, extract, hosted_request, request_body
from dspy_answer import INSTRUCTIONS, SCHEMA, check_output
from excerpts import render_packet
from retrieval import BM25

URL = "https://api.groq.com/openai/v1/chat/completions"
COHORTS = ("dev", "fresh", "new_finqa", "controls")
TUNE_IDS = {"financebench_id_00605", "financebench_id_02987", "financebench_id_03029"}


def append_json(path, data):
    with path.open("a") as stream:
        print(json.dumps(data, ensure_ascii=False), file=stream)


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def archived_cases(name):
    traces = {r["case_id"]: r for r in read_lines(f"results/answer_v2_{name}_groq.jsonl")}
    alignment = json.loads(Path("results/answer_label_alignment.json").read_text())
    for row in read_lines(ROOT / f"answer_v2_{name}_packets.jsonl"):
        trace = traces.pop(row["case_id"])
        packet = row["5"]
        if (trace["model"] != GROQ_MODEL or trace["served_model"] != GROQ_MODEL
                or packet_digest(packet["context"]) != trace["5"]["context_sha256"]):
            raise ValueError(f"Baseline packet or model mismatch for {row['case_id']}")
        aligned = alignment.get(row["case_id"])
        row["citation_scored"] = name == "dev" or aligned["expected"] == aligned["aligned"]
        restored = score_response(row, packet["excerpts"], json.loads(trace["5"]["raw"] or "{}"))
        if any(restored[key] != trace["5"][key] for key in restored):
            raise ValueError(f"Baseline grade mismatch for {row['case_id']}")
        yield row, trace


def new_finqa_cases():
    seen = FINBENCH_TICKERS | {
        row["id"].split("/")[0] for row in json.loads(Path("data/finqa.json").read_text())
    }
    for archive in ("answer_v2_fresh_groq", "case_study_heldout_groq"):
        seen |= {row["group_id"] for row in read_lines(f"results/{archive}.jsonl")}
    for row in checked(ROOT / "finqa-test.json"):
        group = row["id"].split("/")[0]
        qa = row["qa"]
        if group in seen or number(str(qa["answer"])) is None or not qa["gold_inds"]:
            continue
        units = {f"text_{i}": line for i, line in enumerate(row["pre_text"] + row["post_text"])}
        header, *body = row["table"]
        for i, cells in enumerate(body, 1):
            units[f"table_{i}"] = " | ".join(f"{h}: {v}" for h, v in zip(header, cells, strict=True))
        units["table_0"] = " | ".join(header)
        ids = list(units)
        ranking = BM25(list(units.values())).search(qa["question"], k=5)
        excerpts = [dict(id=i, page=page, text=units[ids[page]])
                    for i, (page, _) in enumerate(ranking, 1)]
        yield dict(case_id=row["id"], group_id=group, suite="dev", question=qa["question"],
                   answer=str(qa["answer"]), citation_scored=True,
                   gold_pages=[ids.index(key) for key in qa["gold_inds"]],
                   other_label="supplied-page evidence units",
                   **{"5": dict(context=render_packet(excerpts), excerpts=excerpts)}), None


def cases(name):
    if name == "new_finqa":
        yield from new_finqa_cases()
    elif name == "controls":
        for row, trace in archived_cases("fresh"):
            if row["has_control"]:
                yield {**row, "citation_scored": False,
                       "5": dict(context="", excerpts=[])}, {"5": trace["control"]}
    else:
        yield from archived_cases(name)


class Hosted:
    def __init__(self, key, path, delay):
        self.key = key
        self.path = path
        self.delay = delay
        self.last_start = 0
        self.cache = {row["request_sha256"]: row for row in read_lines(path)} if path.exists() else {}

    def request(self, payload, stage):
        signature = digest(payload)
        if signature in self.cache:
            return self.cache[signature]
        remaining = self.delay - (perf_counter() - self.last_start)
        if remaining > 0:
            sleep(remaining)
        self.last_start = start = perf_counter()
        try:
            response = hosted_request(URL, payload, self.key, retry=True)
        except RuntimeError as exc:
            if "json_validate_failed" not in str(exc):
                raise
            result = dict(raw="", input_tokens=0, output_tokens=0, cached_tokens=0, schema_failed=True)
        else:
            if response.get("model") != GROQ_MODEL:
                raise ValueError("Unexpected served model")
            raw, inp, out, cached = extract("groq", response)
            result = dict(raw=raw, input_tokens=inp, output_tokens=out, cached_tokens=cached,
                          schema_failed=False)
        result.update(request_sha256=signature, stage=stage, generation_ms=1000*(perf_counter()-start))
        result["list_price_usd"] = dollar_estimate(
            "groq", result["input_tokens"], result["output_tokens"], result["cached_tokens"]
        )
        append_json(self.path, result)
        self.cache[signature] = result
        return result

    def operands(self, question, context, instructions, stage):
        payload = request_body("groq", question, context)
        payload["messages"][0]["content"] = (
            instructions + "\n\n"
            "Return JSON with expression, operands, and percent. Operand order defines x1, x2, etc. "
            "Each operand has value (a decimal string), quote (verbatim text with its source number), "
            "and excerpt_id (the first number in the excerpt label). The expression uses only the "
            "cited variables, arithmetic (+ - * /), parentheses, and unit constants "
            "1, 2, 100, 1000, 1000000, 1000000000. Use the empty expression and empty operands "
            "for missing evidence."
        )
        payload["response_format"]["json_schema"].update(name="financial_operands", schema=SCHEMA)
        return self.request(payload, stage)


def optimize(transport, manifest):
    import dspy

    class FilingOperands(dspy.Signature):
        question: str = dspy.InputField()
        context: str = dspy.InputField(desc="Numbered filing excerpts")
        raw: str = dspy.OutputField(desc="JSON operand extraction, expression, and percentage flag")

    class HostedLM(dspy.BaseLM):
        def __call__(self, prompt=None, messages=None, **kwargs):
            opts = {**self.kwargs, **kwargs}
            payload = dict(model=GROQ_MODEL, messages=messages or [{"role": "user", "content": prompt}],
                           temperature=opts["temperature"], max_completion_tokens=1200,
                           reasoning_effort="low")
            if opts.get("response_format") is not None:
                payload["response_format"] = {"type": "json_object"}
            if opts.get("rollout_id") is not None:
                payload["seed"] = opts["rollout_id"]
            return [transport.request(payload, "propose")["raw"]]

    class FilingAdapter(dspy.ChatAdapter):
        def __call__(self, lm, lm_kwargs, signature, demos, inputs):
            if list(signature.output_fields) == ["raw"]:
                result = transport.operands(**inputs, instructions=signature.instructions, stage="tune")
                return [{"raw": result["raw"]}]
            return super().__call__(lm, lm_kwargs, signature, demos, inputs)

    def metric(example, pred, trace=None):
        answer, _ = check_output(pred.raw, example.excerpts)
        return score_response(example.case, example.excerpts, answer)["outcome"]

    fit, tune = [], []
    for case, _ in cases("dev"):
        packet = case["5"]
        example = dspy.Example(question=case["question"], context=packet["context"], case=case,
                               excerpts=packet["excerpts"]).with_inputs("question", "context")
        (fit if case["case_id"] in TUNE_IDS else tune).append(example)
    if {e.case["group_id"] for e in fit} & {e.case["group_id"] for e in tune}:
        raise ValueError("Overlapping development issuers")
    lm = HostedLM(GROQ_MODEL, cache=False)
    student = dspy.Predict(FilingOperands.with_instructions(INSTRUCTIONS))
    optimizer = dspy.MIPROv2(metric=metric, prompt_model=lm, task_model=lm, auto=None,
                             num_candidates=3, num_threads=1, max_bootstrapped_demos=0,
                             max_labeled_demos=0, max_errors=1, seed=42)
    with dspy.context(lm=lm, adapter=FilingAdapter()):
        compiled = optimizer.compile(student, trainset=fit, valset=tune, num_trials=5,
                                     minibatch=False, program_aware_proposer=False,
                                     data_aware_proposer=False, fewshot_aware_proposer=False)
    return {**manifest, "fit_ids": [e.case["case_id"] for e in fit],
            "tune_ids": [e.case["case_id"] for e in tune],
            "handwritten": INSTRUCTIONS, "optimized": compiled.signature.instructions,
            "tune_score": compiled.score}


def evaluate(transport, output, name, prompt):
    done = {(r["case_id"], r["arm"]) for r in read_lines(output)} if output.exists() else set()
    base = "baseline"
    for case, archived in cases(name):
        packet = case["5"]
        context, excerpts = packet["context"], packet["excerpts"]
        for arm in (base, "handwritten", "optimized"):
            if (case["case_id"], arm) in done:
                continue
            if arm == base:
                response = (archived["5"] if archived else transport.request(
                    request_body("groq", case["question"], context), name))
                try:
                    answer = json.loads(response["raw"] or "{}")
                except ValueError:
                    answer = {}
                validation = None
            else:
                response = transport.operands(case["question"], context, prompt[arm], name)
                answer, validation = check_output(response["raw"], excerpts)
            grade = score_response(case, excerpts, answer)
            append_json(output, dict(
                case_id=case["case_id"], group_id=case["group_id"], arm=arm,
                model=GROQ_MODEL, reference=case["answer"],
                citation_scored=case["citation_scored"], from_archive=bool(archived and arm == base),
                packed_complete=coverage(case, excerpts) == set(
                    case["target"] if case["suite"] == "fresh" else case["gold_pages"]
                ),
                context_sha256=packet_digest(context), raw=response["raw"],
                validation=validation, **grade,
                **{k: response[k] for k in ("input_tokens", "output_tokens", "cached_tokens",
                                           "list_price_usd", "generation_ms")},
            ))
        print(f"{name} {case['case_id']} graded", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "dspy")
    parser.add_argument("--delay", type=float, default=3.0)
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=COHORTS)
    args = parser.parse_args()
    key = args.key_file.read_text().strip() if args.key_file else os.environ.get("GROQ_API_KEY")
    if not key:
        parser.error("Provide GROQ_API_KEY or a key file")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    provider = Hosted(key, args.work_dir / "calls.jsonl", args.delay)
    prompt_path = args.work_dir / "prompt.json"
    manifest = dict(protocol=2, model=GROQ_MODEL, dspy_version="3.2.1", seed=42,
                    calculator_sha256=hashlib.sha256(Path("dspy_answer.py").read_bytes()).hexdigest())
    if prompt_path.exists():
        prompt = json.loads(prompt_path.read_text())
        if any(prompt[k] != v for k, v in manifest.items()):
            raise ValueError("Use a new work directory for this protocol")
    else:
        prompt = optimize(provider, manifest)
        prompt_path.write_text(json.dumps(prompt, indent=2) + "\n")
    print("DSPy prompt frozen", flush=True)
    for name in args.cohorts:
        evaluate(provider, args.work_dir / f"{name}.jsonl", name, prompt)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
