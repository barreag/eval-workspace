"""Run the frozen DSPy financial comparison through a local llama.cpp server."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter

from answer_cases import ROOT, read_lines
from case_study_eval import request, request_body
from dspy_answer import SCHEMA
from dspy_eval import OPERAND_FORMAT, append_json, digest, evaluate, optimize

MODEL = "Qwen2.5-1.5B-Instruct-Q4_K_M"
CHECKPOINT_SHA = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
ANSWER_TOKENS = 192
PROPOSAL_TOKENS = 256
PROPOSAL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["proposed_instruction"],
    "properties": {"proposed_instruction": {"type": "string"}},
}


def chat_prompt(messages):
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages) + (
        "<|im_start|>assistant\n"
    )


class Local:
    model = MODEL

    def __init__(self, server, path):
        self.server = server
        self.path = path
        self.cache = {row["request_sha256"]: row for row in read_lines(path)} if path.exists() else {}

    def complete(self, payload, stage):
        signature = digest(dict(checkpoint=CHECKPOINT_SHA, payload=payload))
        if signature in self.cache:
            return self.cache[signature]
        start = perf_counter()
        response = request(self.server + "/completion", payload)
        elapsed = 1000 * (perf_counter() - start)
        if response.get("truncated"):
            raise ValueError("Local context truncated")
        raw = response["content"]
        try:
            schema_failed = not isinstance(json.loads(raw), dict)
        except ValueError:
            schema_failed = True
        timings = response["timings"]
        result = dict(
            raw=raw, input_tokens=response["tokens_evaluated"], output_tokens=timings["predicted_n"],
            cached_tokens=timings.get("cache_n", 0), generation_ms=elapsed, list_price_usd=0.0,
            schema_failed=schema_failed, request_sha256=signature, stage=stage,
            stop_type=response.get("stop_type"), model=self.model,
        )
        append_json(self.path, result)
        self.cache[signature] = result
        return result

    def direct(self, question, context, stage):
        payload = request_body("local", question, context)
        payload.update(n_predict=ANSWER_TOKENS, cache_prompt=True)
        return self.complete(payload, stage)

    def operands(self, question, context, instructions, stage):
        messages = [
            {"role": "system", "content": instructions + "\n\n" + OPERAND_FORMAT},
            {"role": "user", "content": f"Question: {question}\n\nExcerpts:\n{context}"},
        ]
        return self.complete(dict(prompt=chat_prompt(messages), json_schema=SCHEMA, temperature=0,
                                  seed=42, n_predict=ANSWER_TOKENS, cache_prompt=True), stage)

    def propose(self, messages, options):
        result = self.complete(dict(prompt=chat_prompt(messages), json_schema=PROPOSAL_SCHEMA,
                                    temperature=options["temperature"], seed=options.get("rollout_id", 42),
                                    n_predict=PROPOSAL_TOKENS, cache_prompt=True), "propose")
        return result["raw"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18129)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "qwen.gguf")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "dspy-v3-local-qwen15")
    args = parser.parse_args()
    server = f"http://127.0.0.1:{args.port}"
    props = request(server + "/props")
    with args.checkpoint.open("rb") as checkpoint:
        checkpoint_sha = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if (Path(props["model_path"]).resolve() != args.checkpoint.resolve()
            or checkpoint_sha != CHECKPOINT_SHA):
        raise ValueError("The local server must use the pinned Qwen checkpoint")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    provider = Local(server, args.work_dir / "calls.jsonl")
    prompt_path = args.work_dir / "prompt.json"
    manifest = dict(protocol="3-local", model=MODEL, checkpoint_sha256=CHECKPOINT_SHA,
                    dspy_version="3.2.1", seed=42, answer_tokens=ANSWER_TOKENS,
                    proposal_tokens=PROPOSAL_TOKENS,
                    direct_template_sha256=digest(request_body("local", "", "")),
                    operand_format_sha256=digest(OPERAND_FORMAT),
                    calculator_sha256=hashlib.sha256(Path("dspy_answer.py").read_bytes()).hexdigest(),
                    citations_sha256=hashlib.sha256(Path("financial_citations.py").read_bytes()).hexdigest())
    if prompt_path.exists():
        prompt = json.loads(prompt_path.read_text())
        if any(prompt.get(key) != value for key, value in manifest.items()):
            raise ValueError("Use a new work directory for this protocol")
    else:
        prompt = optimize(provider, manifest, json_proposer=True)
        prompt_path.write_text(json.dumps(prompt, indent=2) + "\n")
    print("Local DSPy prompt frozen", flush=True)
    evaluate(provider, args.work_dir / "financial_holdout.jsonl", "financial_holdout", prompt)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
