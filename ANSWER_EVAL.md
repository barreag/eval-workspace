# Top-five versus top-15 answer evaluation

Run the same slot-reserved router on both arms. One arm can draw excerpts
from its first five units and the other from its first 15. Both get the same
768-token evidence cap, query, passage construction, selection algorithm,
Qwen2.5-0.5B-Instruct Q4_K_M checkpoint, and greedy generation settings.
The packer scores windows once against the same fixed pool before restricting
eligibility. Model outputs can answer with cited excerpts or abstain.

- **Fresh companies.** One deterministic numeric case per ticker from the
  DocFinQA test split, joined by normalized question to official FinQA test
  evidence and answers. Exclude tickers in FinanceBench or the FinQA dev
  archive. Use 460-word units from the full filing text because this export
  lacks physical page offsets. Annual-report PDF retrieval was unavailable.
- **Physical pages.** Use the frozen FinanceBench dev files and the archived
  page labels. A fixed hash orders numeric cases within two slices. Take
  up to four incomplete and six complete cases from the archived slot arm.
  This targeted development replay is descriptive.
- **Abstention controls.** Repeat a small fixed set of fresh questions with
  empty excerpts. Any substantive answer on these controls lacks supplied
  evidence, even if its value happens to match the public answer.

Primary outcome is the fraction of questions with a correct numeric answer
and verified citations on the **same** response. Score numerical correctness
against the FinQA/FinanceBench display answer with half a display-unit of
rounding tolerance. Report numeric correctness separately from citation
checks, abstention, candidate evidence coverage, packed evidence coverage,
and p95 latency. A correct value with unverifiable citations earns no primary
credit. The automatic citation check is conservative and depends on label
matching. No LLM judge or answer labels enter retrieval or generation.

The original 1.5B configuration took 44 seconds for a 1,011-token smoke
prompt. Before scoring benchmark cases, the CPU run was fixed at 0.5B and
768 evidence tokens so the entire paired sample could run locally.

The physical-page cohort includes the Ulta buyback question (00605), whose
reference leads with a numeric percentage followed by a fiscal-calendar
explanation. The scalar percentage is the evaluated label. Other narrative
or multi-value answers are excluded. The physical-page support check verifies
that citations point to the annotated pages and to supplied excerpts.
The full-text suite checks cited excerpts against FinQA evidence fragments
and table rows. Neither automatic check establishes semantic entailment.
Identical rendered prompts can share one greedy completion. The recorded model
time for a reused prompt is the time measured on its first execution.

## Reproduce

Use the cached FinanceBench dev pages and FinQA dev exclusion set from the
earlier experiments. Fetch these pinned inputs into `data/answer_eval`.

| Input | Source |
|---|---|
| `docfinqa.json` | [DocFinQA test at 64ebaff](https://huggingface.co/datasets/kensho/DocFinQA/resolve/64ebaff62f692495bcc182f45cf9a9606251b19b/test.json) |
| `finqa-test.json` | [FinQA test at 0f16e28](https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/test.json) |
| `qwen-small.gguf` | [Qwen2.5-0.5B-Instruct Q4_K_M at 9217f5d](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf) |
| `llama-server` | [llama.cpp b13876](https://github.com/ggml-org/llama.cpp/releases/tag/b13876) |

The Qwen artifact SHA-256 is
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
The loader checks both benchmark hashes. The experiment used the ARM64 CPU
release of llama.cpp and retrieval-lab at `cb9f6f4`.

```sh
llama-server -m data/answer_eval/qwen-small.gguf --host 127.0.0.1 --port 18129 \
  --ctx-size 2048 --parallel 1 --threads 4 --threads-batch 6 --n-gpu-layers 0
```

In another terminal, use a disposable clone and archive existing answer traces
before a new run. Re-running with the same files resumes missing cases.

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
python3 answer_eval.py fresh
python3 answer_eval.py dev
python3 answer_report.py > ANSWER_RESULTS.md
python3 -m unittest
```
