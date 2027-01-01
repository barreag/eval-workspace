# Reporting-year verification replay

The router caught both reproduced Ford errors on the 12-question full-filing replay. Both questions asked for FY2024. The cited values were from FY2023. No supported answer was withheld.

| Outcome | Previous router | Router with year verification |
|---|---:|---:|
| Supported correct | 2/12 | 2/12 |
| Numeric correct | 5/12 | 5/12 |
| Wrong numeric answers returned | 6 | 4 |
| Abstentions | 1 | 3 |
| Cases sent to graph search | 1 | 3 |
| Additional model calls | 0 | 0 |

The checks use the returned value and cited excerpt IDs. For a direct lookup with one explicit requested year, the verifier finds the labeled row on the original cited page and resolves the number against dated columns or repeated year-specific tables. The verifier confirms a mismatch only when it resolves the cited value exclusively to a different year. It does not use the numeric reference answer or the annotated page. Risk threshold **0.716** and the graph expansion rules are unchanged.

| Flagged question | Returned figure, USD millions | Requested year | Year in original cited row |
|---|---:|---:|---:|
| Ford consolidated revenue | 176,191 | 2024 | 2023 |
| Ford vehicle, parts and accessories revenue | 161,052 | 2024 | 2023 |

The original packed excerpts inherited misleading year headers. Looking up the cited rows on the original page disambiguated both values. Neither case produced an eligible change to the evidence packet, so the router withheld the answer. A graph retry after a confirmed mismatch is eligible for selection only when it returns usable citations and the verifier resolves the value to the requested year.

The verifier found a matching year on three questions, a mismatch on two, and no decisive mapping on seven. It leaves calculations, requests spanning several years, and ambiguous source layouts to the existing policy. Verifying the year does not prove the row answers the question. For example, Cheniere's FY2024 contract revenue did come from 2024, but it was the wrong metric for a total revenue question.

This is a regression replay on the same four-issuer cohort that exposed the errors. The original Qwen3-4B output, lexical ranking, evidence-packet digest, and original grade were checked for all 12 questions. The replay made no live generation requests. The year check took 0.31 ms at the median and 0.92 ms at the 95th percentile (nearest rank). The unchanged overall score means the gain was fewer wrong answers returned, with a corresponding increase in abstention.

[Per-case traces](results/graph_answer_year_replay.jsonl) · [Frozen policy](graph_answer_year_policy.json) · [Original experiment](GRAPH_FALLBACK_RESULTS.md)

The later [packer replay](YEAR_PACKER_RESULTS.md) corrects the source of the two misleading headers. The archived scorecard remains reproducible in report mode. A strict replay of the earlier evidence requires the earlier packer, since the current packer changes the evidence digests for three questions.

## Reproduce

Use the Python environment and PDF cache from the graph fallback experiment.

```sh
export PYTHONPATH=../retrieval-lab
python3 graph_fallback_eval.py replay --provider local --workers 1 \
  --policy graph_answer_year_policy.json \
  --baseline-trace results/graph_fallback_local.jsonl \
  --output data/graph_fallback/answer_year_check.jsonl
python3 graph_fallback_eval.py report --provider local --workers 1 \
  --policy graph_answer_year_policy.json \
  --baseline-trace results/graph_fallback_local.jsonl \
  --output data/graph_fallback/answer_year_check.jsonl
```
