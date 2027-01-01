# Local Qwen DSPy comparison on the frozen financial holdout

This comparison scores the current answer prompt, the handwritten cited calculator, and the DSPy-selected calculator on the same **21 frozen questions from seven previously unused issuers**. All three arms used the pinned **Qwen2.5-1.5B-Instruct Q4_K_M** checkpoint, schema-constrained local generation, a 192-token output ceiling, the corrected excerpt packer, and the protocol 3 holdout grader. Hosted Groq scores stay separate.

DSPy selected instructions only on the original FinanceBench development split. Every MIPROv2 trial scored **0/4** on the four selection cases, so the optimizer kept the handwritten extraction prompt. The handwritten and DSPy arms therefore share identical holdout completions.

**Keep the current local answer prompt as the local baseline.** None of the three arms produced a supported correct answer. The calculator workflow converted wrong numeric answers into abstentions and truncated JSON. It did not recover a grounded value.

[Protocol](DSPY_FINANCIAL_HOLDOUT.md) · [Frozen prompt](results/dspy_v3_local_qwen15/prompt.json) · [Per-case traces](results/dspy_v3_local_qwen15/financial_holdout.jsonl) · [Call log](results/dspy_v3_local_qwen15/calls.jsonl)

## Results

21 questions, 7 issuers. Checkpoint SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`. Manifest SHA-256 `e5907be76d2d1350f024f35d3a56933080da66d7cae9421b22ea042d4001a638`.

| Arm | Supported correct | Numeric correct | Abstained | Wrong numeric | Invalid | Generation p50 s | Generation p95 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current prompt | 0/21 | 1/21 | 0 | 20 | 0 | 42.53 | 56.97 |
| Handwritten + calculator | 0/21 | 0/21 | 15 | 0 | 6 | 71.79 | 134.49 |
| DSPy + calculator | 0/21 | 0/21 | 15 | 0 | 6 | 71.79 | 134.49 |

Supported answer wins / ties / losses versus the current prompt: **0 / 21 / 0**.

Nine of the 21 packets contained every labeled signed source cell. That evidence gap applied equally to all three arms. Unique local requests: **60** (15 development, 3 proposals, 42 holdout). List-price equivalent: **$0.0000**. Holdout schema failures: **6**, all calculator generations that hit the 192-token ceiling.

| Issuer | Packed complete | Current prompt supported | Calculator supported |
|---|---:|---:|---:|
| COIN | 0/3 | 0/3 | 0/3 |
| DASH | 1/3 | 0/3 | 0/3 |
| DUOL | 1/3 | 0/3 | 0/3 |
| PLTR | 0/3 | 0/3 | 0/3 |
| RBLX | 2/3 | 0/3 | 0/3 |
| RIVN | 2/3 | 0/3 | 0/3 |
| UBER | 3/3 | 0/3 | 0/3 |

The earlier hosted packer comparison on this same cohort, using `openai/gpt-oss-120b`, scored **5/21** supported answers and **9/21** numeric answers. Those hosted results measure a different model and are not a paired local baseline.

## Failure review

The current prompt returned one numerically correct value. On Roblox’s FY2024 loss from operations it answered **-1063.317**, matching the reference after the thousands-to-millions convention. The cited excerpts included the labeled statement page and three other pages, including an accounting-policy page. The frozen grader requires every cited excerpt to match the labeled source, so the answer received no supported credit.

DoorDash’s reported FY2024 operating-loss percentage was packed as `(1)%`. The current prompt returned **-38**, the dollar loss from a neighboring table. Uber’s reported FY2024 operating margin was packed as **6%**. The current prompt returned **6** without the percent sign, which the unit check rejects.

The calculator never emitted a scored numeric answer. Fifteen cases abstained after a validation check. The most common causes were the wrong operand count for the requested lookup or calculation (**6**) and a quote that was not a verbatim span in the cited excerpt (**5**). Two cases failed the accounting-sign check, one used the wrong year column, and one quoted a number that was absent from the cited text.

On Duolingo’s FY2023 operating loss, the packet contained `Income (loss) from operations | 62,595 | (13,259) | (65,195)`. The calculator copied **62,595**, the FY2024 thousands figure, and the period check abstained. On Rivian’s revenue-growth question the packet contained `Total revenues (Note 4) | 1,658 | 4,434 | 4,970`. The calculator wrote `((4970 - 4434) / 4434) * 100`, which is the requested growth, but the quotes named the row and year without the figures, so the quote check abstained.

Six calculator responses were cut off at 192 tokens while quoting long table rows. Those traces are invalid JSON. The 192-token ceiling was frozen with the local protocol before this holdout was scored.

## Decision

The local 1.5B checkpoint could not turn these full-filing packets into supported answers under either workflow. DSPy had no development signal to prefer a rewritten instruction. Keep the current local prompt as the local default. The next answer-quality test on this checkpoint needs a stronger extractor, a higher frozen output ceiling, or both, measured on a fresh issuer set. These 21 questions have now been used for packer scoring and this local DSPy comparison.

## Reproduce

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
../.dspy-venv/bin/python dspy_local_eval.py --port 18129
python3 dspy_report.py --work-dir data/answer_eval/dspy-v3-local-qwen15 --cohorts financial_holdout
python3 -m unittest discover
```

The saved traces in `results/dspy_v3_local_qwen15/` match the completed work directory. Resume uses the request cache in that work directory.
