# Evidence and answer evaluation protocol

## Diagnosis

Use the three previously reviewed FinanceBench development filings for Ulta
buybacks, Activision fixed asset turnover, and 3M capital expenditure.
Freeze the question, scalar answer, and source fragments in the existing
annotations. Run each question in the following three conditions for every
provider.

| Condition | Content supplied |
|---|---|
| Gold | Source rows or sentences that match each reviewed fragment, with local headers |
| Retrieved | The complete original text of the first five ranked physical pages |
| Packed | Excerpts from those same five pages under a 768-token cap |

The gold arm controls evidence availability. The retrieved arm preserves raw
page content, which means prompt length and the amount of distracting text vary
across conditions. The packed arm measures the effect of that compression.
The answer instruction, schema and score checks stay fixed across conditions.
The local runner checks that the entire raw input fits its context.

A supported correct answer passes scalar comparison at the reference
precision and cites supplied excerpts that collectively contain all reviewed
source fragments on the labeled pages. Extra unsubstantiated citations
fail support. Report numeric accuracy, supported accuracy, abstention and
latency separately. These binary source checks do not certify entailment.

## Independent holdout

Use eight pinned [FinRank](https://github.com/datanxt/FinRank) cases from
different issuers outside the previous FinanceBench and FinQA companies.
Choose one direct numeric lookup per issuer from the benchmark questions
and review its numeric reference and labeled passage before any inference.
Record the frozen manifest in `finrank_holdout.json`. Baseline and intervention
use the same five ranked passages and the same 768-token limit. The legacy
packer uses fixed windows. The new packer uses row-aware excerpts. Apply the
same answer provider to both. Count support only if the cited positive passage
excerpt contains the checked scalar.

FinRank pools annotated passages with curated hard negatives. This holdout
tests provenance-sensitive passage selection. Its results describe that pool
and do not establish full-filing or open-corpus retrieval gains. The sample
is intentionally narrow and too small for a deployment decision.

## Run

Keep the public source corpus under ignored `data/answer_eval`. The FinRank
source is pinned at commit `3fba8c4a7e7803e0e7f51e7238f3a72418e1d706`
and checked against SHA-256
`bf03090f4fbedc14d4794749e950f4d9ff2003959f57b3e397e3468774c09caf`.
Download it from the [pinned FinRank file](https://raw.githubusercontent.com/datanxt/FinRank/3fba8c4a7e7803e0e7f51e7238f3a72418e1d706/FinRank.jsonl).
Reuse the [answer replay setup](ANSWER_V2.md) and existing FinanceBench cache.

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
python case_study_eval.py diagnostic --prepare
python case_study_eval.py heldout --prepare
```

For the local Qwen2.5-0.5B run, use the pinned `qwen-small.gguf` artifact
from [the first answer experiment](ANSWER_EVAL.md) and set llama-server to
`--port 18131 --ctx-size 8192 --parallel 1 --n-gpu-layers 0`. The serving
model hash is checked before inference.

```sh
python case_study_eval.py diagnostic --provider local
python case_study_eval.py heldout --provider local
```

For the direct OpenAI benchmark, set `OPENAI_API_KEY` through the process
environment or pass `--key-file` pointing to a private file outside the repo.
The runner uses [GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini)
via the Responses API and disables response storage. The same conditions can
run on Groq with `GROQ_API_KEY` and `--provider groq`, using
[OpenAI gpt-oss-120b](https://console.groq.com/docs/model/openai/gpt-oss-120b).
These are distinct model and provider configurations. Groq offers a
[free tier](https://console.groq.com/docs/rate-limits) with account-level limits.
Published rate estimates use reported token counts and provider price lists.
They do not assume account discounts or credits.

```sh
python case_study_eval.py diagnostic --provider openai
python case_study_eval.py heldout --provider openai
python case_study_eval.py diagnostic --provider groq
python case_study_eval.py heldout --provider groq
python answer_v2_hosted.py dev --provider groq
python answer_v2_hosted.py fresh --provider groq
python case_study_report.py > CASE_STUDY.md
```

Each provider can resume the unscored conditions without repeating completed
requests. Model downloads and paid calls stay out of CI. CI checks packet
contracts, grader corruption cases, and archived case-level results.
