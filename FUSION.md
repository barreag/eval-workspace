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
