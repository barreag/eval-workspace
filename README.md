# Retrieval evaluation workspace

Reproduce the initial development review with Python 3.11+, Git, Bash, curl and GNU sha256sum.
Run from this repository with a virtual environment active.

```sh
git clone https://github.com/barreag/retrieval-lab ../retrieval-lab
git -C ../retrieval-lab checkout 7388edfa2045854cb22e8d4386ec46603bc3dd2c
git clone https://github.com/barreag/design-ai-evals-skill ../eval-skill
git -C ../eval-skill checkout 51940b28f051589cd2b438dfdb1771c8b8e53ab7
python -m pip install -r ../retrieval-lab/requirements.txt
bash fetch.sh
PYTHONPATH=../eval-skill/scripts python split.py
git diff --exit-code splits.json
PYTHONPATH=../retrieval-lab python inspect_dev.py
```

[FinanceBench](https://github.com/patronus-ai/financebench) provides 150 questions
over 84 filings. Files stay local. The skill's group_split with seed 42 partitions
by company. Dev, selection and blind test have 62/62/26 questions, 14/13/5 companies
and 37/34/13 filings respectively. The trace collector only searches dev. Each
line of data/dev.jsonl contains the query, filing, case ID, annotated page offsets
and ranked page-score pairs. No evidence text enters the search engine.

## Initial error review

These are deliberately selected examples. They give no estimate of prevalence.
Page offsets start at zero. All three evidence pages were present in extracted text.

| FinanceBench ID | Filing and task | First result | Annotated page and rank | Hypothesis |
|---|---|---|---|---|
| 03029 | 3M FY2018 capex | Other comprehensive income | 59, rank 22 | Cash flow table uses purchases of property, plant and equipment |
| 00807 | 3M Q2 2023 quick ratio | Liquidity commentary | 4, rank 91 | Balance sheet lists inputs to a derived ratio |
| 01865 | 3M FY2022 growth excluding M&A | Health Care segment | 24, rank 68 | Comparing segments needs a broader table |

Review precedes grader design and tuning per the [eval skill](https://github.com/barreag/design-ai-evals-skill).
See the [experiment protocol](https://github.com/barreag/retrieval-lab/blob/main/PLAN.md).

## Reproduce the completed climb

[Results and company breakdown](RESULTS.md). The review above was accepted.
After the original setup, switch the system to the evaluated revision. Archive the
published results first in a disposable clone. These are replications on exposed
cases. New experiments need a fresh blind sample.

```sh
git -C ../retrieval-lab checkout 7fcb037ff64ca87ac3bbbad92d025ce753b9914c
mv results published
./run.sh dev
./run.sh selection
./run.sh test
python3 report.py
```

The pinned grader and contract are in commit ecc239c. Each stage writes a JSON
record containing its policies, source revision, ranked offsets, missing evidence,
per-case scores and timings. Join case IDs to the pinned questions to replay.
The only variable was query policy. Expand appends finance terms, focus replaces
matched questions with those same terms, and strip removes text after the first
question mark followed by whitespace. No corpus statistics cross filings.

Coverage was 100% by in-range labels. Annotations may omit relevant alternatives.
Complete means every labeled page was retrieved. MRR and binary nDCG use cutoff
five. Latencies summarize per-case medians of 11 warm local searches including
rewriting, excluding parsing and indexing. No paid inference. Index bytes use
pickle protocol 5. The skill validates the contract and computes paired company
intervals with 10,000 draws and seed 42. Its diagnosis probes were inconclusive
because model and prompt interventions were unavailable. Reviewed misses support
testing the query layer without establishing a unique cause.

## Dense retrieval and fusion

See the [fixed transfer protocol](FUSION.md) and [results by company](FUSION_RESULTS.md)
for the separate FinQA evidence-unit and FinanceBench page experiments.

## Passage retrieval and cross-encoder reranking

[Protocol and case review](CHUNKING.md) · [FinanceBench development results](CHUNK_RESULTS.md).

## Reranker replacement

[Reranker comparison protocol and verdict](RERANKER.md) · [FinanceBench results](RERANKER_RESULTS.md)

## Track 1: Structured lexical retrieval

[Track 1 protocol and verdict](TRACK1.md) · [FinanceBench dev ablation and blind FinQA results](TRACK1_RESULTS.md)

## Track 2: Contextual BGE-small hybrid & literature comparison

[Track 2 protocol](TRACK2.md) · [FinanceBench dev and FinQA results](TRACK2_RESULTS.md) · [Recent-paper comparison](LITERATURE.md)

## Multi-statement slot reservation and runtime router

[Router protocol and verdict](ROUTER.md) · [FinanceBench dev and blind FinQA results](ROUTER_RESULTS.md)

## Cited-answer candidate-budget test

See the [paired protocol and router parity notes](ANSWER_EVAL.md) and the
[top-five versus top-15 results](ANSWER_RESULTS.md).

## End-to-end flagship case study

See [CASE_STUDY.md](CASE_STUDY.md) for the three-way failure isolation
(`gold` / `retrieved` / `packed`), `Qwen2.5-0.5B` vs. `Qwen3-4B` vs.
`OpenAI gpt-oss-120b` (Groq free tier) comparison, and eight-issuer held-out
FinRank packer validation. Protocol and packet details:
[CASE_STUDY_PROTOCOL.md](CASE_STUDY_PROTOCOL.md),
[ANSWER_V2.md](ANSWER_V2.md), and
[ANSWER_V2_RESULTS.md](ANSWER_V2_RESULTS.md).

## Track 3: Improved parsing and PageIndex top-layer navigation

See [TRACK3.md](TRACK3.md) for the frozen baseline scorecard and protocol, and
[TRACK3_RESULTS.md](TRACK3_RESULTS.md) for `pymupdf-structured`, `Docling`,
deterministic PageIndex, and LLM PageIndex (`openai/gpt-oss-20b` on Groq)
results against `B0`.

## Track 4: Lazy Docling packing and PageIndex/GraphRAG fusion

See [TRACK4.md](TRACK4.md) for the frozen `B0` protocol and
[TRACK4_RESULTS.md](TRACK4_RESULTS.md) for always-on `Note N` hops, soft
PageIndex fusion, optional FAISS voting, and scout-then-zoom Docling packing.

## DSPy and cited calculation

See [the DSPy protocol](DSPY_EVAL.md) and [the paired results](DSPY_RESULTS.md)
for instruction tuning and the comparison against the current hosted answer prompt.

## Note graph as an answer fallback

See [the frozen policy and full-filing protocol](GRAPH_FALLBACK.md) and
[the fresh-issuer results](GRAPH_FALLBACK_RESULTS.md) for the lexical-first answer
comparison with note expansion on low-confidence cases.
