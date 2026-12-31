# Row-aware excerpts and stronger-generator replay

Both current local arms use Qwen3-4B-Instruct-2507 and up to 768 evidence tokens. The candidate ordering is fixed to the first answer benchmark. The numeric comparison uses all cases. Citation-backed rates use only independently matched labels.

## Evidence packing before inference

| Cohort and pool | Complete packet, old → new |
|---|---:|
| Full filing, top 5 | 3/20 → 5/20 |
| Full filing, top 15 | 3/20 → 4/20 |
| Physical page, top 5 | 5/7 → 6/7 |
| Physical page, top 15 | 3/7 → 6/7 |

## Previously reviewed evidence fragments

| Case | Top 5, old → new | Top 15, old → new |
|---|---:|---:|
| financebench_id_00605 | 0/2 → 0/2 | 0/2 → 2/2 |
| financebench_id_02987 | 1/2 → 2/2 | 1/2 → 2/2 |
| financebench_id_03029 | 0/1 → 1/1 | 0/1 → 1/1 |

## Qwen3-4B-Instruct-2507 — Full filings

20 paired questions across 20 companies.

All evidence labels aligned somewhere in the full filing for 8/20 questions. The remainder still receive a numeric score. They are unscored for annotation-backed citation quality. Evidence coverage counts below are lower bounds.

| Candidate pool | All evidence available | All evidence packed | Numeric correct | Supported correct | Abstained | Format failures | Median evidence tokens | p95 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 6/20 | 5/20 | 6/20 | 3/8 | 3/20 | 0/20 | 751 | 83.69 |
| 15 | 7/20 | 4/20 | 7/20 | 3/8 | 3/20 | 0/20 | 760 | 123.62 |

Supported answer better / tied / worse was 0 / 8 / 0.

Empty-context controls abstained in 4/4 cases.

- Shared runtime router selected the wider response on 1/20 questions. Supported correct was 3/8 with 0 recoveries and 0 regressions.
- Top-five abstention or invalid citation IDs selected the wider response on 3/20 questions. Supported correct was 3/8 with 0 recoveries and 0 regressions.

Numeric top-15 change was +5.00 pp (95% company-bootstrap interval +0.00 to +15.00 pp). Better / tied / worse was 1 / 19 / 0.

## Qwen3-4B-Instruct-2507 — Development physical pages

7 paired questions across 7 companies.

| Candidate pool | All evidence available | All evidence packed | Numeric correct | Supported correct | Abstained | Format failures | Median evidence tokens | p95 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 6/7 | 6/7 | 2/7 | 1/7 | 0/7 | 1/7 | 766 | 93.06 |
| 15 | 7/7 | 6/7 | 3/7 | 1/7 | 0/7 | 0/7 | 764 | 92.01 |

Supported answer better / tied / worse was 0 / 7 / 0.

- Shared runtime router selected the wider response on 0/7 questions. Supported correct was 1/7 with 0 recoveries and 0 regressions.
- Top-five abstention or invalid citation IDs selected the wider response on 1/7 questions. Supported correct was 1/7 with 0 recoveries and 0 regressions.

Numeric top-15 change was +14.29 pp (95% company-bootstrap interval +0.00 to +42.86 pp). Better / tied / worse was 1 / 6 / 0.

## OpenAI gpt-oss-120b on Groq (same frozen row-aware packets)

Reported separately from direct OpenAI Responses API calls. Both arms use `openai/gpt-oss-120b` on Groq's free tier with identical evidence packets, schema, and scoring checks.

## OpenAI gpt-oss-120b (Groq) — Full filings

20 paired questions across 20 companies.

All evidence labels aligned somewhere in the full filing for 8/20 questions. The remainder still receive a numeric score. They are unscored for annotation-backed citation quality. Evidence coverage counts below are lower bounds.

| Candidate pool | All evidence available | All evidence packed | Numeric correct | Supported correct | Abstained | Format failures | Median evidence tokens | p95 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 6/20 | 5/20 | 6/20 | 2/8 | 7/20 | 1/20 | 751 | 1.59 |
| 15 | 7/20 | 4/20 | 7/20 | 2/8 | 6/20 | 0/20 | 760 | 2.05 |

Supported answer better / tied / worse was 0 / 8 / 0.

Empty-context controls abstained in 4/4 cases.

- Shared runtime router selected the wider response on 1/20 questions. Supported correct was 2/8 with 0 recoveries and 0 regressions.
- Top-five abstention or invalid citation IDs selected the wider response on 8/20 questions. Supported correct was 2/8 with 0 recoveries and 0 regressions.

Numeric top-15 change was +5.00 pp (95% company-bootstrap interval +0.00 to +15.00 pp). Better / tied / worse was 1 / 19 / 0.

Groq free-tier cash cost: **$0.00** (44 API requests; 39,615 input / 12,288 cached / 5,259 output tokens; list-price equivalent **$0.0148** total, $0.00034/request).

## OpenAI gpt-oss-120b (Groq) — Development physical pages

7 paired questions across 7 companies.

| Candidate pool | All evidence available | All evidence packed | Numeric correct | Supported correct | Abstained | Format failures | Median evidence tokens | p95 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 6/7 | 6/7 | 3/7 | 3/7 | 3/7 | 0/7 | 766 | 1.25 |
| 15 | 7/7 | 6/7 | 3/7 | 3/7 | 3/7 | 0/7 | 764 | 1.73 |

Supported answer better / tied / worse was 0 / 7 / 0.

- Shared runtime router selected the wider response on 0/7 questions. Supported correct was 3/7 with 0 recoveries and 0 regressions.
- Top-five abstention or invalid citation IDs selected the wider response on 3/7 questions. Supported correct was 3/7 with 0 recoveries and 0 regressions.

Numeric top-15 change was +0.00 pp (95% company-bootstrap interval +0.00 to +0.00 pp). Better / tied / worse was 0 / 7 / 0.

Groq free-tier cash cost: **$0.00** (14 API requests; 14,104 input / 5,376 cached / 1,344 output tokens; list-price equivalent **$0.0047** total, $0.00034/request).

Note: Groq HTTP 400 `json_validate_failed` responses (when the model fails the frozen `SCHEMA_V2` single-scalar constraint) are recorded as `invalid=True` with zero credit and counted in Format failures.

Local latency includes real paired prefix-cache reuse on a shared CPU and is descriptive. It excludes model load and index build. Hosted latency reflects remote Groq inference time per request. The old Qwen2.5-0.5B benchmark used a different generator and calculation prompt; its answer scores cannot isolate the packing effect alone.
