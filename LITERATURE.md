# Benchmarking against recent financial RAG literature (2024–2026)

This document maps `retrieval-lab` against recent peer-reviewed papers and
public benchmarks for financial filing retrieval and QA. **Scope warning:**
only single-filing retrieval metrics over identical pages and queries are
apples-to-apples. Published numbers on multi-document corpora, different
candidate cutoffs, or end-to-end LLM QA cannot be compared directly to our
within-filing Recall@5.

## Literature map

| Paper / Benchmark | Venue / ID | Task & Scope | Key Methodological Idea | Published Headline Numbers | Relation to `retrieval-lab` |
|---|---|---|---|---|---|
| **FinanceBench** | [arXiv:2311.11944](https://arxiv.org/abs/2311.11944) | 150 public QA pairs over 84 corporate SEC filings (10-K/10-Q/8-K/earnings) | Ecological financial QA benchmark requiring exact page evidence and numerical computation | Unoptimized flat-chunk embedding baselines struggle (e.g., open-source baselines report Recall@5 as low as ~7%; optimized metadata+hybrid+LambdaMART pipelines reach ~58–65%+) | Same 84 filings & 150 questions; we isolate within-filing page search (routing separate) |
| **DocFinQA** | [arXiv:2401.06915](https://arxiv.org/abs/2401.06915) | Full-document extension of FinQA (~700 words → ~123k words/doc) | Stress-tests finding exact numerical tables/lines across whole filings | Exposes steep drops for both standard retrieval and long-context LLMs on long SEC filings | Natural next blind full-filing benchmark (`kensho/DocFinQA`, MIT license, `dev.json` ~496 MB) |
| **Financial Report Chunking** | [arXiv:2402.05131](https://arxiv.org/abs/2402.05131) (Jimeno Yepes et al.) | Structural chunking for financial reports on FinanceBench | Element-type chunking (tables, footnotes, headers) instead of arbitrary token windows | End-to-end baseline reproduced by FinSage at **32.62% LLM / 36.88% manual** QA accuracy on FinanceBench | Validates our finding that structure/headers matter; motivates Docling table preservation (Track 3) |
| **Late Chunking / Contextual Retrieval** | [arXiv:2409.04701](https://arxiv.org/abs/2409.04701) & Anthropic (2024) | Long-context chunk embeddings and header/context prepending | Preserve document-level context inside every chunk embedding before retrieval | Eliminates orphaned mid-page snippets losing section/table identity | Track 2 implements deterministic zero-LLM header inheritance + 48-tok overlap (no paid LLM indexing) |
| **FinSage** | ACM CIKM 2025, [arXiv:2504.14493](https://arxiv.org/abs/2504.14493) (Wang et al.) | Multi-aspect RAG on corporate filings & FinanceBench | Multimodal preprocessing + HyDE/metadata sparse-dense retrieval + DPO-tuned reranker | FinanceBench E2E QA: **49.66% LLM / 57.05% manual**; compliance retrieval recall **92.51%**; DPO reranker MRR **0.708** / nDCG **0.812** at R=5 (vs **0.657** / **0.754** BGE) | Explains why off-the-shelf BGE reranker regressed on financial tables without domain fine-tuning |
| **FinDER / FinanceRAG** | ICLR 2025 Workshop, [arXiv:2504.15800](https://arxiv.org/abs/2504.15800) (Choi et al.) & ACM ICAIF 2024 | 5,703 expert-annotated short/ambiguous/acronym-heavy queries (`Linq-AI-Research/FinDER`) | Real professional search queries evaluated with **nDCG@10** and **Recall@100** | Benchmark suite for dense/sparse/reranker evaluation across noisy financial corpora | High-value next external benchmark (`data/train-00000-of-00001.parquet` is 13.1 MB on Hugging Face) |
| **FinAgentBench** | [arXiv:2508.14052](https://arxiv.org/abs/2508.14052) (Choi et al.) | Multi-step agentic retrieval over SEC filings | Separates filing-type routing (10-K/10-Q/8-K) from passage localization | Shows multi-step financial routing remains challenging even for reasoning LLMs | Mirrors `PLAN.md` separation of document routing vs within-filing search |
| **FinMRAGBench** | Findings of ACL 2026 | 887 multimodal QA pairs over annual reports (text, tables, charts) | Cross-document, multi-page retrieval + ReAct computation (`FinMRAGAgent`) | Highlights multi-page, multi-modal evidence integration gaps | Motivates multi-statement decomposition (Track 1) and future multimodal/chart indexing |
| **PageIndex / Hierarchical Tree RAG** | Comparative studies (e.g. [arXiv:2504.14116](https://arxiv.org/abs/2504.14116)) | ToC-guided tree navigation over long SEC filings | LLM traverses document ToC nodes like a human analyst instead of flat vector search | High subset accuracy on FinanceBench (up to ~93.8% in cited setups) at higher LLM latency/cost | Explicitly scheduled as a Track 3 cost-vs-quality baseline in `PLAN.md` |

## What our methodology uniquely contributes

1. **Zero-LLM, sub-millisecond fast tier (Track 1):** `FieldBM25 + decompose`
   reaches **80.11%** dev Recall@5 at **0.960 ms** p95 (`0.87×` raw BM25) and
   transfers blindly to 768 FinQA queries across 88 unseen companies at
   **79.38%** (`+6.90 pp` vs raw BM25, reversing `focus`'s negative transfer).
2. **Controlled single-variable ablations & negative results:** unlike papers
   that report only final system scores, we isolate lexical rewriting,
   multi-statement decomposition, header-weighted bigrams, chunk truncation,
   passage-selection diagnosis, off-the-shelf reranker failure (MiniLM & BGE
   both −11.29 pp), and Track 2 contextual embeddings on identical splits with
   company-clustered bootstrap 95% CIs.
3. **Clear cost/latency Pareto framing:** every stage records build time,
   index bytes, model weight size, and warm p50/p95 latency alongside recall.

## Recommended next benchmarks (strictly out-of-sample)

1. **`Linq-AI-Research/FinDER` (`arXiv:2504.15800`):** 13.1 MB public parquet
   (5,703 queries with ground-truth `references` snippets). Directly stress-tests
   acronym-heavy, short analyst queries under standard `nDCG@10` / `Recall@100`.
2. **`kensho/DocFinQA` (`arXiv:2401.06915`):** MIT-licensed full-filing
   benchmark (`dev.json`, ~496 MB) testing Track 1 & Track 2 on ~123k-word
   unseen SEC filings outside FinanceBench.
3. **End-to-end cited generator + PageIndex comparison (`PLAN.md`):** evaluate
   our retrieved top-5 pages against `FinSage`'s FinanceBench E2E accuracy
   (**49.66% LLM / 57.05% manual**) and a ToC-tree navigator under a matched
   answer model and token/dollar budget.
