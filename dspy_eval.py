"""Compare cited financial answers and optimize only extraction instructions with DSPy."""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from time import perf_counter, sleep

import excerpts as excerpt_packer
from answer_cases import FINBENCH_TICKERS, ROOT, checked, read_lines
from answer_eval import coverage, number, score_response
from answer_v2 import packet_digest
from case_study_eval import GROQ_MODEL, dollar_estimate, extract, hosted_request, request_body
from dspy_answer import INSTRUCTIONS, SCHEMA, check_output
from dspy_financial_holdout import MANIFEST as FINANCIAL_HOLDOUT, financial_holdout_cases, grade_holdout
from excerpts import render_packet
from retrieval import BM25

URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_COHORTS = ("dev", "fresh", "new_finqa", "controls")
COHORTS = (*DEFAULT_COHORTS, "financial_holdout")
TUNE_IDS = {"financebench_id_00605", "financebench_id_02987", "financebench_id_03029"}
HOLDOUT_FORMAT = " Include the % sign if the requested answer is a percentage."
PACKER_BASELINE = Path("results/financial_packer_groq.jsonl")
PACKER_BASELINE_SHA = "548b4eb7d345a258d2df80294c7cbd03d4c246fe67fb1ad42c3795eec4e5e7eb"
DIRECT_TEMPLATE_SHA = "34ac7935b30292d159619ee1e843d42effe2f8c63bd318201d51459d241a904f"
OPERAND_FORMAT = (
    "Return JSON with expression, operands, and percent. Operand order defines x1, x2, etc. "
    "Each operand has value (a signed decimal string with % when quoted as a percent), "
    "quote (verbatim text with its full source number and accounting marks), "
    "and excerpt_id (the first number in the excerpt label). The expression uses only the "
    "cited variables, arithmetic (+ - * /), parentheses, and unit constants "
    "1, 2, 100, 1000, 1000000, 1000000000. Use the empty expression and empty operands "
    "for missing evidence."
)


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
    elif name == "financial_holdout":
        yield from financial_holdout_cases()
    elif name == "controls":
        for row, trace in archived_cases("fresh"):
            if row["has_control"]:
                yield {**row, "citation_scored": False,
                       "5": dict(context="", excerpts=[])}, {"5": trace["control"]}
    else:
        yield from archived_cases(name)


class Hosted:
    model = GROQ_MODEL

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
            response = hosted_request(URL, payload, self.key, retry=True, max_retry_after=90)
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
        payload["messages"][0]["content"] = instructions + "\n\n" + OPERAND_FORMAT
        payload["response_format"]["json_schema"].update(name="financial_operands", schema=SCHEMA)
        return self.request(payload, stage)

    def direct(self, question, context, stage):
        return self.request(request_body("groq", question, context), stage)

    def propose(self, messages, options):
        payload = dict(model=self.model, messages=messages, temperature=options["temperature"],
                       max_completion_tokens=1200, reasoning_effort="low")
        if options.get("response_format") is not None:
            payload["response_format"] = {"type": "json_object"}
        if options.get("rollout_id") is not None:
            payload["seed"] = options["rollout_id"]
        return self.request(payload, "propose")["raw"]


def optimize(transport, manifest, *, json_proposer=False):
    import dspy

    class FilingOperands(dspy.Signature):
        question: str = dspy.InputField()
        context: str = dspy.InputField(desc="Numbered filing excerpts")
        raw: str = dspy.OutputField(desc="JSON operand extraction, expression, and percentage flag")

    class TransportLM(dspy.BaseLM):
        def __call__(self, prompt=None, messages=None, **kwargs):
            opts = {**self.kwargs, **kwargs}
            return [transport.propose(messages or [{"role": "user", "content": prompt}], opts)]

    proposer_adapter = dspy.JSONAdapter if json_proposer else dspy.ChatAdapter

    class FilingAdapter(proposer_adapter):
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
    lm = TransportLM(transport.model, cache=False)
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


def packer_baseline(holdout_sha):
    if (hashlib.sha256(PACKER_BASELINE.read_bytes()).hexdigest() != PACKER_BASELINE_SHA
            or digest(request_body("groq", "", "")) != DIRECT_TEMPLATE_SHA):
        raise ValueError("Archived direct baseline or prompt has changed")
    rows = read_lines(PACKER_BASELINE)
    if len({row["case_id"] for row in rows}) != len(rows) or any(
        row["model"] != GROQ_MODEL or row["manifest"]["provider"] != "groq"
        or row["manifest"]["manifest_sha256"] != holdout_sha for row in rows
    ):
        raise ValueError("Archived packer baseline does not match the holdout or model")
    return {row["case_id"]: row["corrected"] for row in rows}


def evaluate(transport, output, name, prompt, *, replay_packer_baseline=False):
    holdout = name == "financial_holdout"
    holdout_sha = hashlib.sha256(FINANCIAL_HOLDOUT.read_bytes()).hexdigest() if holdout else None
    packer_sha = hashlib.sha256(Path(excerpt_packer.__file__).read_bytes()).hexdigest() if holdout else None
    baseline = packer_baseline(holdout_sha) if holdout and replay_packer_baseline else {}
    baseline_sha = PACKER_BASELINE_SHA if baseline else None
    prompt_sha = digest(prompt)
    prior = read_lines(output) if output.exists() else []
    if holdout and any(row.get("holdout_sha256") != holdout_sha
                       or row.get("holdout_packer_sha256") != packer_sha
                       or row.get("baseline_sha256") != baseline_sha
                       or row.get("prompt_sha256") != prompt_sha for row in prior):
        raise ValueError("Use a new output file after a holdout, packer, baseline, or prompt revision")
    done = {(r["case_id"], r["arm"]) for r in prior}
    base = "baseline"

    for case, archived in cases(name):
        packet = case["5"]
        context, excerpts = packet["context"], packet["excerpts"]
        question = case["question"]
        if holdout:
            question += HOLDOUT_FORMAT
        if baseline:
            stored = baseline[case["case_id"]]
            if stored["context_sha256"] != packet_digest(context):
                raise ValueError(f"Archived baseline packet changed for {case['case_id']}")
            archived = {"5": stored}
        for arm in (base, "handwritten", "optimized"):
            if (case["case_id"], arm) in done:
                continue
            if arm == base:
                response = (archived["5"] if archived else transport.direct(question, context, name))
                try:
                    answer = json.loads(response["raw"] or "{}")
                except ValueError:
                    answer = {}
                if not isinstance(answer, dict):
                    answer = {}
                validation = None
            else:
                response = transport.operands(question, context, prompt[arm], name)
                answer, validation = check_output(response["raw"], excerpts, contract=case.get("contract"))
            if holdout:
                grade = grade_holdout(case, excerpts, answer)
                if arm == base and baseline and any(response[k] != v for k, v in grade.items()):
                    raise ValueError(f"Archived baseline grade changed for {case['case_id']}")
                grade["answer"] = answer.get("a", "")
                packed_complete = packet["packed_complete"]
            else:
                grade = score_response(case, excerpts, answer)
                packed_complete = coverage(case, excerpts) == set(
                    case["target"] if case["suite"] == "fresh" else case["gold_pages"]
                )
            append_json(output, dict(
                case_id=case["case_id"], group_id=case["group_id"], arm=arm,
                model=transport.model, reference=case["answer"],
                citation_scored=case["citation_scored"], from_archive=bool(archived and arm == base),
                packed_complete=packed_complete,
                holdout_sha256=holdout_sha,
                holdout_packer_sha256=packer_sha,
                baseline_sha256=baseline_sha,
                prompt_sha256=prompt_sha,
                context_sha256=packet_digest(context), raw=response["raw"],
                validation=validation, **grade,
                **{k: response[k] for k in ("input_tokens", "output_tokens", "cached_tokens",
                                           "list_price_usd", "generation_ms")},
            ))
        print(f"{name} {case['case_id']} graded", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "dspy-v3")
    parser.add_argument("--delay", type=float, default=3.0)
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=DEFAULT_COHORTS)
    parser.add_argument("--replay-packer-baseline", action="store_true")
    args = parser.parse_args()
    key = args.key_file.read_text().strip() if args.key_file else os.environ.get("GROQ_API_KEY")
    if not key:
        parser.error("Provide GROQ_API_KEY or a key file")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    provider = Hosted(key, args.work_dir / "calls.jsonl", args.delay)
    prompt_path = args.work_dir / "prompt.json"
    manifest = dict(protocol=3, model=GROQ_MODEL, dspy_version="3.2.1", seed=42,
                    calculator_sha256=hashlib.sha256(Path("dspy_answer.py").read_bytes()).hexdigest(),
                    citations_sha256=hashlib.sha256(Path("financial_citations.py").read_bytes()).hexdigest())
    if prompt_path.exists():
        prompt = json.loads(prompt_path.read_text())
        if any(prompt[k] != v for k, v in manifest.items()):
            raise ValueError("Use a new work directory for this protocol")
    else:
        prompt = optimize(provider, manifest)
        prompt_path.write_text(json.dumps(prompt, indent=2) + "\n")
    print("DSPy prompt frozen", flush=True)
    for name in args.cohorts:
        evaluate(provider, args.work_dir / f"{name}.jsonl", name, prompt,
                 replay_packer_baseline=args.replay_packer_baseline)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
