# Note-reference fallback on fresh filings

This comparison keeps the current financial retrieval path and checks for a graph retry only after the first answer. The note IDs now match across case, and the index is cached by ordered page text. The cache holds up to 16 document versions.

The lexical baseline reproduced the archived first five pages on all **62/62** FinanceBench development questions. The case and cache fixes also preserved all 62 archived plain note-graph rankings. Four targeted graph tests cover mixed-case note IDs, edited or reordered pages, LRU eviction, and the boundary at the frozen risk threshold. The evaluator also tests that a discarded retry still incurs its cost and latency.

The fresh comparison uses **12 manually sourced questions across four previously unused issuers’ full FY2024 filings**. Eight questions use note disclosures and four use primary statements. The lexical risk threshold was fixed at **0.716** before inspecting holdout retrieval. Both arms use the same answer generator, schema, packer and evidence budget. The Groq endpoint returned HTTP 429 on the first holdout request in each hosted attempt. It produced no paired holdout result. The completed comparison below uses the local Qwen3-4B checkpoint. The first local run hit a request timeout. The evaluator kept the two completed cases and resumed with a longer timeout and per-case checkpointing. Timings describe the actual shared CPU replay and can include queueing and prefix reuse. Local inference incurred no API charge. CPU resource use was not priced.

A retrieval-only check after freezing the sample found only one question where the note rules could change the candidate set even if every answer were flagged. The Ford deferred-revenue case already ranked the labeled page first. The candidate would have replaced the fifth page with a page from the market-risk discussion, while keeping the labeled page. The first answer on this case was structurally usable and its risk was 0.415, so the frozen gate did not request a retry.

[Protocol, source PDFs, and reproduction](GRAPH_FALLBACK.md) · [Frozen policy](graph_fallback_policy.json) · [Per-case traces](results/graph_fallback_local.jsonl)

## Paired results

12 questions across 4 issuers.

| Arm | Supported correct | Numeric correct | Abstained | Wrong numeric | Recall@5 | Model calls | List USD | p50 s | p95 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lexical | 2/12 | 5/12 | 1 | 6 | 83.33% | 12 | $0.00000 | 141.34 | 232.46 |
| routed | 2/12 | 5/12 | 1 | 6 | 83.33% | 12 | $0.00000 | 141.35 | 232.46 |

Escalated for graph search: 1. Retried: 0. Selected: 0.
Supported answer wins / ties / losses: 0 / 12 / 0.

| Arm | Input tokens | Output tokens | Median local work (ms) |
|---|---:|---:|---:|
| lexical | 4,992 | 422 | 852.87 |
| routed | 4,992 | 422 | 883.18 |

| Question | Route | Hop pages | Retried | Lexical answer | Routed answer |
|---|---|---|---|---|---|
| F-total-revenue | below_threshold | [] | False | 176191 | 176191 |
| F-vehicle-revenue | below_threshold | [] | False | 161052 | 161052 |
| F-current-deferred | below_threshold | [] | False | 1912 | 1912 |
| LNG-total-revenue | below_threshold | [] | False | 15414 | 15414 |
| LNG-terminal-construction | below_threshold | [] | False | 5486 | 5486 |
| LNG-supply-net-assets | below_threshold | [] | False | -848 | -848 |
| MRNA-rd | below_threshold | [] | False | 4543 | 4543 |
| MRNA-grant-revenue | below_threshold | [] | False | 37 | 37 |
| MRNA-inventory-drop | below_threshold | [] | False | 85 | 85 |
| TSLA-auto-sales | below_threshold | [] | False | 69717 | 69717 |
| TSLA-ai-infrastructure | below_threshold | [] | False | 5152 | 5152 |
| TSLA-auto-depreciation | hard_rule | [] | False | MISSING_EVIDENCE | MISSING_EVIDENCE |

## Interpretation

The graph gate did not improve supported accuracy on this holdout. It flagged one Tesla answer that abstained and found no explicit note hop from its first five pages. The other 11 responses passed the gate, including six wrong numbers. There were no second model calls. The median paired routing overhead was 2.19 ms, and p95 total latency was the same to two decimal places. This comparison measures what the frozen fallback does in this sample. It leaves the answer impact of a graph retry unmeasured.

The lexical arm found the labeled page on 10 of 12 questions. Only five packed contexts contained every frozen anchor. The lower 2/12 supported answer score exposes failures after retrieval as well. For example, the model answered Ford's FY2024 vehicles, parts and accessories question with the 2023 figure of 161,052 million. The same packed evidence contained the correct 2024 figure of 167,218 million. The citation-format check and the low aggregate risk score allowed the wrong-year answer through.

Keep the lexical pipeline as the default. The cache and ID repairs improve correctness of the optional graph path. On this sample, preserving that path as an experiment avoided promoting a pipeline with no measured answer gain. The four-issuer slice is small, and its local-model findings do not establish what the hosted model would do.
