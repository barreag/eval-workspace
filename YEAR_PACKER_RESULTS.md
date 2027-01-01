# Preserving the year on separately stacked tables

Ford's filing prints its revenue breakdown as separate tables for 2022, 2023 and 2024. In PDF text, the next table's year can immediately follow the previous table's last numeric cell. The old packer treated that year as another cell and continued attaching the first table's year header to the following rows.

The packer now recognizes a repeated opening layout beneath different standalone years. It stops collecting cells at the next annual header, replaces the active year, and retains the shared section text and units. Consecutive year columns in a single table still use the existing path. The period verifier uses the same rules for locating stacked tables on the original source page. The verifier still checks the underlying cited row and value.

## Paired replay

The comparison uses the same 12 questions, four PDF filings, first five lexical pages, 768-token budget, Qwen3-4B checkpoint and grading rules. It retains the previously frozen 0.716 routing threshold and year verification. The runner reuses a saved model response only if the case and exact rendered evidence digest match. It generates a new answer for changed packets and scores both sets with the existing value and citation checks.

This is a regression replay on already inspected cases. The subset with new inference ran with two local workers. The other latency records came from the prior run, so the combined timing cannot measure a packer speed difference.

[Previous reporting-year replay](ANSWER_YEAR_RESULTS.md) · [Original 12-question protocol](GRAPH_FALLBACK.md)

## Results

| Outcome | Previous packer + year check | Corrected packer + year check |
|---|---:|---:|
| Supported correct | 2/12 | **4/12** |
| Numeric correct | 5/12 | **7/12** |
| Packets containing all labeled evidence | 5/12 | **6/12** |
| Wrong numeric answers returned | 4 | 4 |
| Abstentions | 3 | **1** |
| Recall@5 | 83.33% | 83.33% |

Both Ford questions moved from an abstention to a supported FY2024 answer. On the consolidated revenue question, the corrected packet included the 2024 consolidated statement value of **184,992 million**, and the model cited it. On the vehicle, parts and accessories question, the packed revenue note correctly assigned **167,218 million** to 2024, and the model cited that row. Before year verification, the old packer had led to FY2023 values on both.

Three packets changed. The two Ford cases and Moderna's inventory case received fresh local completions. Moderna stayed numerically correct, and its citations still fell short of the unchanged grader's support rule. The other nine questions reused their saved completions. There were two supported wins, ten ties and zero losses. No graph retry ran and no hosted calls were made.

[Paired result records](results/graph_year_packer_local.jsonl)

## Reproduce

Start the local Qwen3-4B server with the checkpoint in the graph protocol. Use two server slots with `--ctx-size 4096 --parallel 2` for the replay below.

```sh
export PYTHONPATH=../retrieval-lab
python3 graph_fallback_eval.py repack --provider local --workers 2 \
  --policy graph_answer_year_policy.json \
  --baseline-trace results/graph_answer_year_replay.jsonl \
  --output data/graph_fallback/year_packer_rerun.jsonl
```
