# Fixed dense retrieval and fusion comparison

Use all FinQA development cases outside FinanceBench tickers for one external
comparison. Score the original text sentences and table rows within the supplied
page, retaining header row zero. No prior retrieval scores enter the index.
Replay the three reviewed FinanceBench misses separately for diagnosis.

Compare raw and focused BM25, raw-query MiniLM and equal-weight RRF over the first
20 focused and dense hits with constant 60. Rank ties prefer earlier unit IDs.
Primary contrast is RRF minus focus on mean annotated-unit recall@5 with a paired
company bootstrap. Also check complete retrieval, valid labels and warm p95 at
most twice focus. The other comparisons are descriptive. No selection or tuning
on this set. FinQA is a transfer check, not a new blind FinanceBench split.

## Reproduce

Use the sibling checkouts described in the README, with retrieval-lab at
1699432 and design-ai-evals-skill at 51940b2. The code that produced the
FinQA rankings is frozen at bf2e4c2 in this repo. Use Python 3.14 and Bash
in an isolated clone. Keep the original grading files in results.

```sh
python -m pip install -r ../retrieval-lab/requirements.txt -r ../retrieval-lab/requirements-dense.txt
(cd ../retrieval-lab && ./fetch-model.sh)
./fetch.sh
curl -fsSL https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/dev.json -o data/finqa.json
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
python prepare.py dev
python inspect_dev.py
mkdir archived
mv results/{finqa.jsonl,replay.jsonl,pages.jsonl,summary.json,page_summary.json} archived/
python fusion.py
python page_replay.py
python -m unittest
python fusion_report.py > FUSION_RESULTS.md
```

## Interpretation

- [FinQA](https://github.com/czyssrs/FinQA) supplies a page per question.
  Candidate IDs are offsets into the concatenated pre/post text or original
  table. Each row after the first pairs cells with row-zero labels. Repeated
  pages are reindexed for each question. There are 264 distinct filenames.
  Period-only lines remain in the corpus to preserve offsets. Some questions
  have more than five evidence units, so perfect completeness can be impossible.
  The ticker exclusion list is in fusion.py. No answers, programs, annotated
  evidence strings or precomputed relevance scores enter the search functions.
- FinQA latency is the median of three warm trials per question after a warmup.
  RRF includes both searches in series and fusion. Build costs include document
  embedding, exclude model loading, and sum over repeated page builds. Sizes use
  pickle protocol 5 for BM25 and FAISS serialization for vectors, excluding
  model weights, original text and tokenizer. No paid inference calls.
- The FinanceBench dev replay uses one timing sample per question and builds
  each filing once. The three-case diagnostic is recorded separately in
  results/replay.jsonl. The page and evidence-unit workloads overlapped on a
  shared ARM64 CPU, so timings are approximate. We used one ONNX session per
  process with two intra-op threads. Dense inputs truncate at 256 tokens.
- Recall is the mean fraction of distinct gold IDs found in five. Complete means
  every ID was found. Both ranks and gains use the same five-hit cutoff.
  Intervals use the eval skill's 10,000 paired company draws with seed 42.
  Each JSONL record includes both retrieved and missed IDs. The report lists
  wins and losses by issuer. Replayed FinanceBench cases are descriptive only.

## Decision

Keep both new arms opt-in. [Full results](FUSION_RESULTS.md) show that fusion
helped on both tasks relative to focused BM25, but its FinQA p95 was 33.08 ms
against a 1.84 ms ceiling. The primary FinQA gain was 8.36 percentage points.
Dense alone led on these short units. Even raw BM25 beat the focused rewrite
here, so the table-specific rules do not transfer reliably.

On FinanceBench dev, fusion reached 75% page recall, with a gain interval
spanning zero. Three of the ten improved queries concerned the same J&J
separation. The three reviewed 3M cases all remained in the top five with fusion,
but capex and quick ratio fell from first to fifth. Dense alone missed all three.
Truncation is a plausible contributor on long pages. A controlled passage-to-page
experiment would be needed to test it. Neither set is an untouched FinanceBench
test. Do not use these results as evidence of improved answer accuracy.
