# Did the reranker see the evidence?

## Annotated excerpts across development

62 questions and 77 question–gold-page pairs. Counts require all strictly narrower label excerpts to match. Multiple excerpts can span passages.

Among the 63 gold pages in the top-ten pools:

| Excerpt status | Gold pages |
|---|---:|
| All excerpts in selected passage | 5 |
| All excerpts in another existing passage | 1 |
| Aligned to page, no single passage covers all excerpts | 11 |
| One or more excerpts could not be matched | 17 |
| No narrower excerpt available | 29 |

## Lost gold pages

The 13 queries with a net loss dropped 13 gold pages from the fused top five. The audit uses manually chosen page-local evidence fragments from the original FinanceBench annotations, answers and filings.

| Evidence location | Lost gold pages |
|---|---:|
| Already visible to reranker | 7 |
| Visible together in a different existing passage | 2 |
| Split across passages or across a chunk boundary | 4 |

## Fixed-candidate replay on the regressions

| Input to cross-encoder | Recall@5 | Queries improved vs archived cross |
|---|---:|---:|
| Original passage | 7.69% | 0 |
| Evidence-bearing existing passage where available | 15.38% | 1 |
| Existing passage or stitched evidence lines | 15.38% | 1 |

Fused top-five recall was 96.15% on these cases. Perfect ordering within the same ten candidates would reach 96.15%.

| Case | Changed pages with existing chunks | Changed pages with span probe | Original recall | Existing recall | Span recall |
|---|---|---|---:|---:|---:|
| financebench_id_04672 | — | — | 0.00% | 0.00% | 0.00% |
| financebench_id_01865 | — | — | 0.00% | 0.00% | 0.00% |
| financebench_id_00807 | — | 4 | 0.00% | 0.00% | 0.00% |
| financebench_id_02987 | — | — | 50.00% | 50.00% | 50.00% |
| financebench_id_07966 | 72 | 72 | 50.00% | 50.00% | 50.00% |
| financebench_id_02608 | — | 55 | 0.00% | 0.00% | 0.00% |
| financebench_id_01902 | — | — | 0.00% | 0.00% | 0.00% |
| financebench_id_00956 | — | — | 0.00% | 0.00% | 0.00% |
| financebench_id_00382 | 12 | 12 | 0.00% | 100.00% | 100.00% |
| financebench_id_01912 | — | 3 | 0.00% | 0.00% | 0.00% |
| financebench_id_00605 | — | — | 0.00% | 0.00% | 0.00% |
| financebench_id_00606 | — | — | 0.00% | 0.00% | 0.00% |
| financebench_id_00216 | — | 55 | 0.00% | 0.00% | 0.00% |

## Check with independently scored candidates

Changing one pair in quantized batch inference also shifted logits for untouched pairs. Scoring every candidate separately controls for that effect. Compare each probe with the independently scored original passages.

| Input | Recall@5 | Better / tied / worse |
|---|---:|---:|
| baseline | 7.69% | 0 / 13 / 0 |
| existing | 15.38% | 1 / 12 / 0 |
| span_probe | 23.08% | 2 / 11 / 0 |
