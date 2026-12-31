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
