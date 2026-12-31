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

Run `PYTHONPATH=../retrieval-lab python3 answer_alignment.py` to regenerate
the full-filing label alignment archive. Strict annotation-backed accuracy
uses cases for which every evidence fragment can be aligned somewhere in the
filing. Numeric correctness keeps all eligible paired cases. Alignment
changes only the reporting denominator and never enters the router, excerpt
packer, or generator.

A separate regression check called the shared runtime router on all 62
FinanceBench dev questions. Its lexical top-five ranking and risk score both
reproduced the archived values on every case. Unsearchable PDFs, empty matches,
missing hybrid hits and invalid thresholds now return an escalation.

## Generator diagnostic

The 0.5B model failed to answer any fresh question correctly. Replay the
cases where both arms packed every matched evidence fragment with the
[Qwen2.5-1.5B-Instruct Q4_K_M checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf).
The larger artifact SHA-256 is
`6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`.
Restart the same server with that model and run `python3 answer_probe.py`.
The diagnostic verifies packed excerpt IDs and token counts against the
first run. It holds the prompts, model family, budget and generation settings
fixed while changing model size. The three evidence-complete pairs are a
diagnostic subset of the original sample.

## Verdict

The wider pool found one additional complete evidence set in each cohort.
That did not carry through to answer accuracy. On fresh issuers, the number
of fully packed cases stayed at three. On physical pages it fell from five
to three. The Ulta buyback question shows the gap. Page 2 entered the wider
pool, but the prompt still omitted the two repurchase values.

The 0.5B model answered zero fresh questions correctly and gave a number
on one of four empty-context controls. On the seven physical-page questions,
one top-five response gave the right number with extra off-label citations.
There were zero supported correct answers in either arm. The 1.5B model also
missed all three evidence-complete fresh pairs. For the termination-percentage
case, both prompts included the two required counts and the 1.5B model still
returned an incorrect percentage.

These results do not support promoting a wider default or refitting a routing
threshold on this sample. The diagnostic is limited by the small generators,
the fresh-set evidence alignment rate of eight of 20, and the small targeted
physical-page cohort.
