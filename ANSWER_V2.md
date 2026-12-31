# Row-aware excerpts and stronger generator

Replay all 20 DocFinQA/FinQA full-text pairs and seven FinanceBench
physical-page pairs from the first [answer benchmark](ANSWER_EVAL.md).
These are previously evaluated cases. Both current arms use the archived
candidate orders, the exact 768-token evidence cap, row-aware packing,
and the pinned Qwen3-4B-Instruct-2507 Q4_0 checkpoint. The old traces stay
available as a joint baseline for the earlier packer and generator.

Score the same binary numeric and annotation-backed citation checks as in
the first round. Retain the eight-case fresh-set citation denominator and
four empty-context controls. Allow a short calculation expression before
the numeric answer. Prompt cache can reuse prefixes in the paired replay.
The model choice and calculation prompt change together, so the answer
comparison with the old run is a joint system comparison. The recorded
pre-generation evidence coverage compares the packing change separately.

The packer preserves extracted row labels, values and nearby column or
statement headings. It uses question-term specificity, metric phrases,
a shared top-five core up to half the budget, and a diversity penalty for
repeated pages. All proposed excerpts come from the original ranked units.
The archived FinanceBench anchors are used only to inspect whether the
new packets capture familiar misses. There is no evidence-label input to
retrieval, packing or generation.

## Reproduce

Use retrieval-lab at `f7ff1b3` and the data cache from the first answer
benchmark. Fetch the artifacts below into `data/answer_eval`.

| File | Pinned artifact | SHA-256 |
|---|---|---|
| `qwen3-4b-q4_0.gguf` | [Qwen3-4B-Instruct-2507 Q4_0](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_0.gguf) | `e0ba675d86ab277c61701c6793659b2ae801d95e3be791464c321e6fbf613be2` |
| `qwen3-tokenizer.json` | [Qwen3 tokenizer](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/cdbee75f17c01a7cc42f958dc650907174af0554/tokenizer.json) | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |

The replay verifies that llama.cpp counts the same evidence tokens as
the offline tokenizer. Use llama.cpp b13876 and CPU threads as below.

```sh
llama-server -m data/answer_eval/qwen3-4b-q4_0.gguf --host 127.0.0.1 --port 18129 \
  --ctx-size 2048 --parallel 1 --threads 4 --threads-batch 6 --n-gpu-layers 0
```

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
python answer_v2.py prepare
python answer_v2.py dev
python answer_v2.py fresh
python answer_v2_report.py > ANSWER_V2_RESULTS.md
python -m unittest
```

A development-only schema smoke test exposed a prose explanation in the
numeric field. Before the scored replay, the answer schema was constrained
to a numeric string or `MISSING_EVIDENCE`, a short calculation expression
and up to four citation IDs. The final replay uses that schema in every arm.
