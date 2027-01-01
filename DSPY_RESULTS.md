# DSPy and cited calculation results

DSPy kept the handwritten extraction prompt. Each of the two proposed rewrites tied it at **1/4** grounded answers on the four development selection cases. The calculator workflow tied the current prompt on FinanceBench development (**3/7**) and lost one grounded answer on the archived DocFinQA comparison (**2/8 → 1/8**). Keep the current answer prompt as the baseline.

All 27 completed questions used the same top-five evidence packets and Groq gpt-oss-120b model ID. The baseline outcomes came from the archived hosted run and were rescored with the existing grader. The handwritten and DSPy-selected prompts were identical, so those two rows reuse the same completions. For DocFinQA, grounded accuracy uses the eight questions with all labels aligned somewhere in the filing. Numeric accuracy and abstention use all twenty.

On DocFinQA, the calculator workflow reduced wrong numeric answers from **6 to 2** and increased abstentions from **7 to 13**. Among the fifteen packets without all labeled evidence, wrong answers fell from **4 to 1**. Seven candidate answers failed the verbatim quote check. The single grounded regression was Merck's 2013-to-2012 ratio. The model extracted the two required values, but rewrote the second quote and requested an extra multiplication by 100. The quote check caused the abstention. The earlier Activision regression was a calculator allowlist bug exposed on development data. The corrected run accepts division by two and recovers the baseline-supported answer for that case.

Groq returned HTTP 429 with zero remaining requests in its quota window when the previously unused FinQA cohort started. No paired result is available for those nine cases or for the four candidate empty-evidence controls. The results below support a comparison on the fixed replays. They do not establish an improvement on a newly opened issuer set. Generation latency includes provider retry waits in the new run. The baseline latency was archived from an earlier run, so tail latency does not isolate the added cost of arithmetic or validation.

The corrected run recorded **38 unique successful requests**, equivalent to **$0.0199** at the repository's recorded token prices. The development pilot used 22 additional successful requests, equivalent to **$0.0123**. The quota-blocked requests produced no evaluated output.

[Protocol and resume command](DSPY_EVAL.md) · [Frozen prompt](results/dspy/prompt.json) · [Per-case FinanceBench](results/dspy/dev.jsonl) · [Per-case DocFinQA](results/dspy/fresh.jsonl)

## Scorecard

| Cohort | Arm | Grounded correct | Numeric correct | Abstained | Wrong numeric | Invalid | Generation p95 s |
|---|---|---:|---:|---:|---:|---:|---:|
| FinanceBench development (7 questions, 7 issuers) | Current prompt | 3/7 | 3/7 | 3 | 1 | 0 | 1.03 |
| FinanceBench development (7 questions, 7 issuers) | Handwritten + calculator | 3/7 | 3/7 | 3 | 1 | 0 | 14.57 |
| FinanceBench development (7 questions, 7 issuers) | DSPy + calculator | 3/7 | 3/7 | 3 | 1 | 0 | 14.57 |
| Archived DocFinQA replay (20 questions, 20 issuers) | Current prompt | 2/8 | 6/20 | 7 | 6 | 1 | 1.21 |
| Archived DocFinQA replay (20 questions, 20 issuers) | Handwritten + calculator | 1/8 | 5/20 | 13 | 2 | 0 | 11.39 |
| Archived DocFinQA replay (20 questions, 20 issuers) | DSPy + calculator | 1/8 | 5/20 | 13 | 2 | 0 | 11.39 |

| Cohort | Arm | Case | Baseline | Candidate | Validation | Change |
|---|---|---|---|---|---|---|
| fresh | handwritten | MRK/2013/page_125.pdf-3 | 3.625 | MISSING_EVIDENCE | quote_not_in_excerpt | loss |
| fresh | optimized | MRK/2013/page_125.pdf-3 | 3.625 | MISSING_EVIDENCE | quote_not_in_excerpt | loss |

| Cohort | Arm | Validation outcome | Count |
|---|---|---|---:|
| dev | handwritten | model_abstained | 3 |
| dev | optimized | model_abstained | 3 |
| fresh | handwritten | model_abstained | 6 |
| fresh | handwritten | quote_not_in_excerpt | 7 |
| fresh | optimized | model_abstained | 6 |
| fresh | optimized | quote_not_in_excerpt | 7 |

| Cohort | Arm | Packets missing labeled evidence | Numeric answers | Wrong numeric answers |
|---|---|---:|---:|---:|
| dev | baseline | 1 | 0 | 0 |
| dev | handwritten | 1 | 0 | 0 |
| dev | optimized | 1 | 0 | 0 |
| fresh | baseline | 15 | 8 | 4 |
| fresh | handwritten | 15 | 5 | 1 |
| fresh | optimized | 15 | 5 | 1 |

| Stage | Unique requests | Input tokens | Output tokens | List USD |
|---|---:|---:|---:|---:|
| fresh | 20 | 21,841 | 4,794 | $0.0099 |
| propose | 3 | 1,434 | 1,816 | $0.0018 |
| tune | 15 | 20,874 | 2,285 | $0.0082 |

Unique requests: 38. List price: $0.0199.
Provider schema failures: 0.
