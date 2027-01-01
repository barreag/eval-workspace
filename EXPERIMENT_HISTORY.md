# Retrieval Lab experiment history

The original query rewrite raised FinanceBench blind-test page Recall@5 from **36.54% to 65.38%**. Subsequent development experiments raised page recall to **86.56%** with a fast lexical pipeline and **90.59%** with experimental PageIndex fusion. The strongest controlled end-to-end packing result came from eight held-out FinRank issuers. With the same model and candidate pool, row-aware packing improved supported answers from **4/8 to 5/8**.

## What we measured

| Dataset | Sample | What we scored |
|---|---|---|
| FinanceBench | 62 dev, 62 selection, 26 blind test questions, split by company | Evidence pages within a known filing. Small dev slices also tested answer generation and PDF parsing. |
| FinQA | 768 questions from 88 companies outside the FinanceBench sample | Sentences and table rows within a supplied page. A router transfer test held out 44 of these companies. |
| DocFinQA | 20 questions from 20 fresh issuers | Evidence from full-filing text and numeric answers. Eight questions had full label alignment for strict citation scoring. |
| FinRank | 8 questions from 8 unseen issuers | Numeric answers and citations from curated passages with hard negatives. |

**Recall@5** averages the fraction of labeled evidence found in the first five results. **Complete@5** counts questions for which all labeled evidence was found. **MRR@5** rewards putting the first relevant hit near the top. A **supported correct** answer must have both the right value and citations that pass the evidence checks. Retrieval metrics use pages on FinanceBench and smaller evidence units on FinQA. Latency figures belong to their specific workloads and timing protocols.

## 1. Error review and query rewriting

The initial human review approved three diagnoses on 3M filings.

| Question | Why the evidence was missed | Evidence page rank, raw → focused |
|---|---|---:|
| FY2018 capex | The cash-flow statement called it “Purchases of property, plant and equipment.” | 22 → 1 |
| Q2 2023 quick ratio | Liquidity commentary matched the wording. The balance sheet contained the inputs for calculating the ratio. | 91 → 1 |
| FY2022 growth excluding M&A | A single segment outranked the broader comparison table. | 68 → 4 |

On FinanceBench dev, raw BM25 scored **41.13%** Recall@5, appending financial terms scored **58.87%**, focused rewriting scored **66.94%**, and stripping trailing question text scored **45.97%**. Focus then beat raw BM25 on selection (**45.16% vs. 13.71%**) and blind test (**65.38% vs. 36.54%**). Blind-test completeness rose from **9/26 to 14/26**. The paired company-bootstrap interval for the **+28.85 pp** test gain was **+10.81 to +81.82 pp** across five test companies. The initial FinanceBench selection and test splits were used in this experiment and were closed to later tuning. [Initial review](README.md#initial-error-review) · [Query policy results](RESULTS.md)

## 2. Dense retrieval, fusion, and reranking

| Experiment | FinanceBench dev Recall@5 | FinQA Recall@5 | Outcome |
|---|---:|---:|---|
| Raw BM25 | 41.13% | 72.48% | Keyword baseline |
| Focused BM25 | 66.94% | 69.69% | Helped on full filings. Raw queries did better on FinQA. |
| MiniLM with FAISS | 49.19% | 80.47% | Dense retrieval performed better on FinQA's shorter evidence units. |
| Whole-page reciprocal rank fusion | 75.00% | 78.05% | Combined focused BM25 and MiniLM. The gain over focus on FinanceBench was uncertain. FinQA p95 was 33.08 ms, above the 1.84 ms guardrail. |
| MiniLM passages pooled to pages | 53.23% | — | Improved over whole-page MiniLM by 4.03 pp. |
| Passage-based fusion | 74.19% | — | Close to the 75.00% whole-page fusion result. |
| Passage fusion + MiniLM cross-encoder | 62.90% | — | Lost 11.29 pp versus passage fusion. |
| Passage fusion + BGE cross-encoder | 62.90% | — | Tied MiniLM for recall on the same candidates. Completeness rose from 58.06% to 61.29%, MRR fell from 0.450 to 0.406, and reranking p95 rose from 1.17 s to 7.48 s. |

The passage audit found that **7 of 13** gold pages lost after reranking already had the evidence visible to MiniLM. Two had the evidence in a different existing passage and four had it split across passages or a chunk boundary. On those 13 regression cases, independently scoring candidates and inserting evidence lines raised recall from **7.69% to 23.08%**. The original fused ranking got **96.15%** on that same slice. Passage selection explained some misses, and the reranker still scored most gold pages too low with the evidence shown. [Dense and fusion results](FUSION_RESULTS.md) · [Chunking results](CHUNK_RESULTS.md) · [Passage diagnosis](PASSAGE_DIAGNOSIS.md) · [Reranker comparison](RERANKER_RESULTS.md)

## 3. Structured lexical search, contextual embeddings, and routing

| Experiment | FinanceBench dev Recall@5 | FinQA Recall@5 |
|---|---:|---:|
| Blend raw and focused BM25 (dual lexical) | 70.97% | 80.18% |
| Separate multi-part queries into component searches (decomposed BM25) | 73.66% | 80.05% |
| Decomposition with separate BM25 fields | 80.11% | 79.38% |
| Structured lexical + MiniLM passages | 79.57% | — |
| Contextual BGE-small reorder of lexical top 15 | 65.05% | — |
| BGE-small dense | — | 84.89% |
| Lexical-first + contextual BGE-small fusion | 81.18% | 83.14% |
| Reserve top-five slots across financial statements | 86.56% | 79.38% |

Structured lexical retrieval reached **74.19%** completeness on FinanceBench dev at **0.96 ms p95** in the lexical ablation. BGE-small fusion added **1.08 pp** recall on dev (95% interval **−1.03 to +4.31 pp**) with **48.67 ms warm p95** and **9.23 s average cold encoding** for a query's candidate pages. On FinQA, BGE-small dense beat MiniLM dense (**84.89% vs. 80.47%**). These contextual embeddings and the earlier BGE cross-encoder were distinct tests.

Statement slots raised dev completeness from **46/62 to 52/62** at **1.10 ms p95**. On the 11 multi-statement questions, recall rose from **56.06% to 92.42%**. Slot reservation improved six dev questions with zero recall regressions and reproduced the structured rankings' recall outcomes on all 768 FinQA cases. [Structured lexical results](TRACK1_RESULTS.md) · [Contextual hybrid results](TRACK2_RESULTS.md) · [Slot and router results](ROUTER_RESULTS.md)

The FinanceBench dev router flagged **19/62** questions to catch **8/10** incomplete retrievals. Its **95.48%** recall at an assumed 90% escalation success rate was a simulation. Applying the FinanceBench-fitted lexical gate to FinQA flagged only **6/768** and caught none of the misses. Refitting score-based signals on 44 FinQA companies and evaluating on 44 different companies (361 questions) raised executed recall from **80.49% to 81.60%** at **21.33%** escalation, or **82.66%** at **52.63%** escalation. The separate human-review gate flagged **17.17%** at its lowest tested load, with **43.55%** precision. The shared runtime router subsequently reproduced the archived lexical results and risk scores on all 62 dev cases and escalated unusable results. [Router curves](ROUTER_RESULTS.md) · [Runtime parity](ANSWER_EVAL.md)

## 4. Top five vs. top 15, evidence packing, and answer models

Both candidate pools shared the same **768-token** evidence budget. Expanding the pool found all evidence for one additional question in each cohort, but the packer still had to fit the required excerpts into the same space.

| Answer configuration | Fresh numeric, top 5 → 15 | Fresh supported, top 5 → 15 | Dev numeric, top 5 → 15 | Dev supported, top 5 → 15 |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B, fixed-window excerpts | 0/20 → 0/20 | 0/8 → 0/8 | 1/7 → 0/7 | 0/7 → 0/7 |
| Qwen3-4B, row-aware excerpts | 6/20 → 7/20 | 3/8 → 3/8 | 2/7 → 3/7 | 1/7 → 1/7 |
| OpenAI gpt-oss-120b on Groq, same row-aware excerpts | 6/20 → 7/20 | 2/8 → 2/8 | 3/7 → 3/7 | 3/7 → 3/7 |

The 1.5B Qwen2.5 replay also scored **0/3** on both candidate budgets on three fresh pairs with complete packed evidence. The observed router decisions and the separate abstention-or-invalid-citation fallback produced zero supported recoveries across the paired evaluations. The row-aware packer improved top-five packet completeness from **3/20 to 5/20** on fresh filings and **5/7 to 6/7** on physical pages. Top-15 packet completeness was **4/20** and **6/7** with the new packer. Empty-context controls abstained on **3/4** for Qwen2.5-0.5B and **4/4** for each stronger model. On fresh top-five prompts, Qwen3-4B p95 was **83.69 s** on local CPU and hosted gpt-oss-120b p95 was **1.59 s**. The data supported retaining top five for the answer pipeline. The v1-to-v2 model comparison also changed the prompt and packer. [Original paired results](ANSWER_RESULTS.md) · [Row-aware and stronger-model results](ANSWER_V2_RESULTS.md)

## 5. Gold, retrieved, and packed evidence

Three reviewed FinanceBench dev questions were replayed with gold excerpts, full top-five page text, and row-aware excerpts from the same top-five pages. Each model used a fixed question, schema, and grader across the three conditions.

| Model | Gold supported | Retrieved supported | Packed supported |
|---|---:|---:|---:|
| Local Qwen2.5-0.5B | 0/3 | 0/3 | 0/3 |
| OpenAI gpt-oss-120b on Groq | 2/3 | 2/3 | 2/3 |

The hosted model answered Activision asset turnover and 3M capex under all three conditions. Packing reduced input tokens by **71%** and **81%** on those two questions. For Ulta buybacks, a required page was missing from the top five, and the hosted model abstained even with gold excerpts where the fiscal-year label differed from the question. Across the case-study runs, the 83 unique gpt-oss-120b requests cost **$0.00** on Groq's free tier (**$0.0310** at the recorded list prices). The direct OpenAI API integration was tested offline. [Failure isolation and cost](CASE_STUDY.md)

## 6. Held-out packer validation

The eight FinRank issuers were excluded from the prior cohorts. Both packers used the same ranked top-five passages, token budget, answer model and grader.

| Model | Complete packet, fixed-window → row-aware | Numeric correct | Supported correct | Abstained | Wrong value |
|---|---:|---:|---:|---:|---:|
| Local Qwen2.5-0.5B | 5/8 → 6/8 | 0/8 → 2/8 | 0/8 → 0/8 | 8/8 → 5/8 | 0/8 → 1/8 |
| OpenAI gpt-oss-120b on Groq | 5/8 → 6/8 | 4/8 → 5/8 | 4/8 → 5/8 | 3/8 → 3/8 | 1/8 → 0/8 |

The row-aware packer preserved the Williams Companies table row and header for ARO trust investments, yielding a cited **$323 million** answer. The hosted model also switched an incorrect answer to an abstention on Amgen, where both packets lacked the labeled evidence. The supported gain was one question on a small curated sample. [Held-out cases and costs](CASE_STUDY.md#3-held-out-issuer-validation-8-unseen-finrank-issuers)

## 7. PDF parsing, PageIndex, and graph retrieval

The frozen financial baseline was plain PyMuPDF with structured lexical search and statement slots. It scored **86.56%** recall and **52/62** complete on FinanceBench dev.

| Approach | FinanceBench dev Recall@5 | Complete@5 | Key result |
|---|---:|---:|---|
| Structured PyMuPDF + statement slots | 84.14% | 50/62 | Structured parse and tree build took 37.83 s for 37 filings. |
| Deterministic tree on structured text, alone / with lexical safety results | 42.74% / 54.03% | 25/62 / 32/62 | The tree often selected the wrong branch. |
| Deterministic tree on plain PyMuPDF + lexical safety results | 62.10% | 38/62 | Recovered four of the ten baseline misses while losing coverage overall. |
| LLM tree on structured text, alone / with lexical safety results | 70.16% / 77.42% | 42/62 / 46/62 | gpt-oss-20b selected branches containing all gold pages on 38/62. Eleven calls failed schema validation. |
| Soft LLM tree boost on structured / plain PyMuPDF | 84.14% / 84.95% | 50/62 / 51/62 | Post-hoc replay. MRR rose to 0.710 / 0.702, from 0.661. |
| Route only flagged cases to soft LLM tree boost | 86.56% | 52/62 | Post-hoc replay. Same recall, MRR 0.665. |
| Follow explicit filing note references | 88.17% | 53/62 | Recovered Verizon Note 7 with no recall regressions at 3.21 ms p95. The gain interval included zero. |
| Note references + PageIndex fusion | 90.59% | 55/62 | Best dev recall. Fixed four baseline misses, regressed on one previously stronger case, and lowered MRR to 0.573. The gain interval included zero. |
| Note references + PageIndex + BGE-small FAISS | 87.10% | 53/62 | 15.39 s p95 on the measured setup. |

On seven dev answers, the soft LLM tree boost lifted packed evidence completeness from **6/7 to 7/7**. Numeric accuracy stayed at **3/7**, and supported answers fell from **3/7 to 2/7**. Full Docling parsing on two CPU filings took **763.6 s for 24 pages**, and recall on their seven questions rose from **71.43% to 78.57%** with completion unchanged at **5/7**. Adding deterministic tree votes over Docling returned recall to **71.43%**. Applying Docling only to ranked pages kept packed completeness at **5/7** and reduced median packed tokens from **766 to 754**. A separately timed five-page parse took **257.7 s**. The Track 4 graph arms measured retrieval and packing. [Parsing, navigation, and answer replay](TRACK3_RESULTS.md) · [Graph and selective Docling results](TRACK4_RESULTS.md)

## 8. Cited calculation, signed validation, and the frozen financial holdout

The calculator workflow asks the model to cite operands, then checks those citations before doing the arithmetic. On the first hosted DSPy replay, prompt search kept the handwritten extraction instructions. The calculator tied FinanceBench development at **3/7** grounded answers and reduced DocFinQA wrong numeric answers from **6 to 2**, with more abstentions. [Hosted DSPy results](DSPY_RESULTS.md)

Protocol 3 repaired accounting-sign checks and froze **21 questions across seven unused issuers**. The paired packer comparison left all 21 packets unchanged and scored **5/21** supported answers with Groq `gpt-oss-120b`. [Packer holdout](FINANCIAL_PACKER_HOLDOUT_RESULTS.md)

The local Qwen2.5-1.5B replay used the same frozen packets. DSPy again kept the handwritten prompt. All three local arms scored **0/21** supported answers. The current prompt got **1/21** values right. The calculator abstained or returned truncated JSON on every question. [Local Qwen comparison](DSPY_LOCAL_QWEN_RESULTS.md)

## Evidence and reproducibility

- The blind FinanceBench improvement applies to the query rewriting experiment. The **90.59%** result comes from the repeatedly used FinanceBench development set. FinQA tests within-page evidence ranking, and the FinRank validation uses curated passages.
- Citation checks are based on matched excerpts or physical page IDs. They do not independently verify that every deduction follows from the cited material. Only **8/20** fresh DocFinQA questions supported full annotation-backed citation scoring.
- The later reports retain slot-reserved lexical retrieval as the fast financial baseline, note-reference expansion as a candidate, and PageIndex fusion as experimental. Hosted timings reflect Groq, and local generation timings reflect CPU inference.
- The repos pin dependencies and run model-free checks for retrieval behavior, grading and saved traces. Experiment reports link their protocols and preserve per-query artifacts in [results](results/). [Evaluation CI](.github/workflows/ci.yml) · [Retrieval CI](https://github.com/barreag/retrieval-lab/blob/b1558cab62925c7d5a950976ed76949a1aae0426/.github/workflows/ci.yml)
