# Reranker replacement comparison

Compare quantized BGE reranker base against the current quantized MS MARCO
MiniLM L6 on all 62 FinanceBench development questions. Replay the archived
top ten passage-fusion candidates, with the same page IDs, passage text,
question, ordering, and top-five page grader. The one changed component is
the cross-encoder, including its native tokenizer. Both receive a 512-token
pair budget and run in two-thread ONNX Runtime CPU sessions.

Replay MiniLM to verify the archived rankings and measure both models
on the same host. Warm each session once on the first query. Alternate which
model scores first, with one timed batch per query. Times measure reranking
only, excluding first-stage retrieval, model loading and index loading. Use the
archived no-reranker order from the same candidate lists as the quality control.
Also report the previous whole-page fusion and focused BM25 quality for context.

Primary comparisons are page recall@5 against MiniLM and against passage
fusion, with paired 95% company-cluster bootstrap intervals from the eval skill
(10,000 draws, seed 42). Report complete evidence, MRR@5, nDCG@5, coverage,
model artifacts and p50/p95 rerank latency. Retain the prior promotion criteria
for the pipeline. To qualify for independent confirmation, the candidate
needs a positive lower bound against fusion, intact completeness and coverage,
and total p95 within twice fusion p95. If reranking alone exceeds that latency
budget, the full pipeline cannot pass. This round uses development cases.

## Reproduce

Use the dev cache from the [passage experiment](CHUNKING.md), retrieval-lab
at `fbbb0e5` and design-ai-evals-skill at `51940b2`. Activate the same
environment used for the dev cache and keep the archived candidate traces.

```sh
(cd ../retrieval-lab && ./fetch-cross.sh && ./fetch-bge.sh)
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
mv results/rerankers.jsonl data/original-rerankers.jsonl
python compare_rerankers.py
python reranker_report.py > RERANKER_RESULTS.md
python -m unittest
```

[Results](RERANKER_RESULTS.md) and [artifact hashes](results/reranker_artifacts.json)
accompany the per-query rankings in [the replay archive](results/rerankers.jsonl).

## Verdict

BGE and MiniLM tied at 62.90% recall@5. Completeness rose from 36 to
38 of 62 questions, while MRR and nDCG fell. The paired interval for
the recall difference spans −7.24 to +8.21 percentage points. Both
rerankers trailed passage fusion at 74.19%. BGE's rerank-only p95 was
7.48 s compared with 1.17 s for MiniLM in the same replay. This exceeds
the full-pipeline latency budget before adding first-stage retrieval.

BGE restored fusion-level recall on four of MiniLM's 13 regressions and
introduced four new regressions relative to fusion. It restored both
annotated pages for Activision's capex ratio (07966) and recovered the
Best Buy net margin page (02608). It still missed the 3M quick-ratio
balance sheet and the 3M segment-growth comparison. This model swap
does not clear the development criteria for promotion. BGE is available
through the CLI as an experimental option.

The timings use two threads on a shared ARM64 host and one measured
batch per model per query. Results apply to the pinned quantized models
and fixed passage inputs. The evaluation covers development questions,
which include cases used for the passage diagnosis.
