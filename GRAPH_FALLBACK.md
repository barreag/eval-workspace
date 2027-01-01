# Test protocol for graph fallback after a lexical answer

Start with the existing financial baseline of PyMuPDF, structured lexical ranking with statement slots, five pages, and row-aware packing. The general retrieval CLI default stays as configured. This experiment enables graph fallback only in the answer comparison.

## Frozen decision

Use the existing lexical risk weights and threshold of **0.716**, recorded in [the policy](graph_fallback_policy.json) before scoring. Flag a lexical answer if it abstains, has an invalid response, lacks usable excerpt IDs, or reaches the risk threshold. Check for explicit note hops only on flagged answers. An eligible hop must still beat the last lexical page on distinctive terms in the opening lines and match at least two such terms. Repack under the same 768-token limit, and call the answer model a second time only if the packet text changes. Accept the retry if it returns a scalar and valid supplied excerpt IDs. Otherwise preserve the first answer. This runtime decision uses no annotated answers or citations.

The note index matches case-insensitive IDs such as `2A` and `2a`. It retains up to 16 ordered page-text snapshots. Editing, adding, removing, or moving text changes the cache key, and returned index lists cannot mutate the cached values.

## Holdout and score

[The frozen questions and source manifest](graph_fallback_cases.json) contain 12 manually sourced numeric questions from four FY2024 filings by Ford, Cheniere Energy, Moderna, and Tesla. These issuers are outside the earlier FinanceBench, FinQA development, DocFinQA, and FinRank evaluated issuer sets. Each filing contributes two note-related questions and one statement lookup. The questions, numeric targets, physical page offsets, and evidence anchors were written before checking retrieval rankings or running inference. This is a small full-filing, issuer-disjoint evaluation with deliberately chosen note questions.

Supported accuracy requires a correct value within the existing grade tolerance and supplied excerpts containing the labeled source anchors. The same grader scores both arms. Report numeric correctness, abstention, wrong numeric answers, answer-path recall, actual retry count, p50 and p95 latency, and model cost. Latency excludes the one-time PDF parse and lexical index build. The same first answer is shared by both arms. The fallback accumulates the risk check, graph and packing work, and any extra generation even when the retry is discarded.

The hosted request was quota-limited at the start of the holdout. The local comparison uses the pinned Qwen3-4B-Instruct checkpoint and generation configuration from [the row-aware answer replay](ANSWER_V2.md) in both arms. The concurrent timings are descriptive of this CPU workload.

## Reproduce

Download the PDF sources in the manifest to `data/graph_fallback/<ticker>.pdf`. The runner verifies all PDF hashes and evidence labels before sending a question to a model. Start the local server from the eval workspace.

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
base=data/answer_eval/llama-b13876
LD_LIBRARY_PATH="$base" "$base/llama-server" -m data/answer_eval/qwen3-4b-q4_0.gguf \
  --host 127.0.0.1 --port 18129 --ctx-size 8192 --parallel 4 \
  --threads 6 --threads-batch 7 --n-gpu-layers 0
```

```sh
PYTHONPATH=../retrieval-lab:../eval-skill/scripts python3 graph_fallback_eval.py run --provider local --workers 4
PYTHONPATH=../retrieval-lab:../eval-skill/scripts python3 graph_fallback_eval.py report --provider local --workers 4
```

The hosted runner accepts `--provider groq --key-file "$GROQ_KEY_FILE"` and writes a separate result file.

## Reporting-year verification

[The year verification replay](ANSWER_YEAR_RESULTS.md) adds a hard rule for direct numeric answers whose cited rows tie the value exclusively to a different year. The lexical risk threshold stays fixed, and the original policy remains available for comparison.
