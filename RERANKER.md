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
