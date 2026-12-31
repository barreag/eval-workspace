# Paired answer benchmark

## Fresh companies with full-filing text

20 paired questions across 20 companies.

All evidence labels aligned somewhere in the full filing for 8/20 questions. The remainder still receive a numeric score. They are unscored for annotation-backed citation quality. Evidence coverage counts below are lower bounds.

| Candidate pool | All evidence available | All evidence packed | Numeric correct | Supported correct | Abstained | Format failures | Median evidence tokens | p95 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 6/20 | 3/20 | 0/20 | 0/8 | 2/20 | 0/20 | 729 | 26.83 |
| 15 | 7/20 | 3/20 | 0/20 | 0/8 | 4/20 | 0/20 | 731 | 29.83 |

Supported answer better / tied / worse was 0 / 8 / 0.

Empty-context controls abstained in 3/4 cases.

- Shared runtime router selected the wider response on 1/20 questions. Supported correct was 0/8 with 0 recoveries and 0 regressions.
- Top-five abstention or invalid citation IDs selected the wider response on 4/20 questions. Supported correct was 0/8 with 0 recoveries and 0 regressions.

## FinanceBench development physical pages

7 paired questions across 7 companies.

| Candidate pool | All evidence available | All evidence packed | Numeric correct | Supported correct | Abstained | Format failures | Median evidence tokens | p95 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 6/7 | 5/7 | 1/7 | 0/7 | 5/7 | 0/7 | 723 | 26.21 |
| 15 | 7/7 | 3/7 | 0/7 | 0/7 | 4/7 | 0/7 | 755 | 29.43 |

Supported answer better / tied / worse was 0 / 7 / 0.

- Shared runtime router selected the wider response on 0/7 questions. Supported correct was 0/7 with 0 recoveries and 0 regressions.
- Top-five abstention or invalid citation IDs selected the wider response on 5/7 questions. Supported correct was 0/7 with 0 recoveries and 0 regressions.

Latency includes warm retrieval, excerpt selection, and local inference. Model loading, filing parsing, and index construction are excluded.
The router rows replay observed paired answers. They use no hypothetical success rate.

## Larger-generator diagnostic

Qwen2.5-1.5B replayed 3 fresh pairs selected because both 0.5B prompts contained every matched evidence fragment. The run used the same packed prompts.

| Candidate pool | Numeric correct | Supported correct |
|---|---:|---:|
| 5 | 0/3 | 0/3 |
| 15 | 0/3 | 0/3 |
