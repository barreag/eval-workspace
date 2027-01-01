# Paired excerpt packer comparison on the frozen financial holdout

This comparison uses all 21 previously frozen questions across seven new issuers. It checks the published SHA-256 hashes for the seven full FY2024 PDFs and the [frozen manifest](dspy_financial_holdout.json). Both packers get the same slot-reserved lexical ranking and a 768-token evidence budget. The previous implementation comes from retrieval-lab commit `320b808fae990c97dd2b1e957508d16fef9a9429`. The corrected implementation comes from `b1558cab62925c7d5a950976ed76949a1aae0426`. The runner loads both files directly from those Git objects.

Both arms use the original direct-answer prompt and the same frozen numeric and cited-cell grader. Only the question and its rendered evidence packet go to the model. The grading process checks the original reference value, requested unit convention, and the signed fiscal-year cells on the labeled pages. Identical rendered packets for a question receive the same stored completion. DSPy is not called in this experiment.

All **21 packet digests were identical** across the two packers. A coverage audit found no page flagged by the corrected stacked-year detector in the seven PDFs, including the 79 unique pages selected in the lexical top fives. An independent sanity check with the same two pinned implementations reproduced the known Ford difference for the same FY2023 source row. The previous implementation attached 2022, while the corrected implementation attached 2023.

The holdout checks behavior across more issuers, including signed values, percentages and multi-year calculations. It measures no change attributable to the year-header repair because the repair had no opportunity to alter a packet in this cohort. The Ford recovery remains separate regression evidence.

## Results

21 questions, 7 issuers, 0 changed packets. Model `openai/gpt-oss-120b`.

| Packer | All anchors packed | All signed cells packed | Supported correct | Numeric correct | Wrong numeric | Abstained | Invalid | Inference p50 s | Inference p95 s | List USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| previous | 10/21 | 9/21 | 5/21 | 9/21 | 6 | 6 | 0 | 0.81 | 1.07 | $0.00797 |
| corrected | 10/21 | 9/21 | 5/21 | 9/21 | 6 | 6 | 0 | 0.81 | 1.07 | $0.00797 |

Actual model requests after deduplication: 21. List-price equivalent: $0.00797.

Supported answer wins / ties / losses: 0 / 21 / 0.

| Issuer | Previous supported | Corrected supported | Changed packets |
|---|---:|---:|---:|
| COIN | 0/3 | 0/3 | 0 |
| DASH | 0/3 | 0/3 | 0 |
| DUOL | 0/3 | 0/3 | 0 |
| PLTR | 0/3 | 0/3 | 0 |
| RBLX | 1/3 | 1/3 | 0 |
| RIVN | 1/3 | 1/3 | 0 |
| UBER | 3/3 | 3/3 | 0 |

## Citation audit

- DoorDash's FY2024 reported operating loss percentage was `(1)%` in the cited row. The model returned `1%`. The frozen grader rejected the sign inversion.
- Coinbase's dollar revenue change matched the reference, but the answer cited an excerpt with **net revenue** figures. The question asked about **total revenue**. The grader rejected the citation.
- The correct Duolingo, Roblox and Rivian answers all cited their labeled statement and also cited a second disclosure with the same values. The frozen grader rejects citations outside the labeled source page, so those three did not receive supported credit. These manual findings leave the frozen scores unchanged.

The seven-issuer score is available for comparing existing systems on these questions. These cases are now exposed through the packer comparison. Keep them out of DSPy prompt search. A fresh final set is needed if the cases guide prompt selection. Independently validating the repaired table layout still requires unseen filings that contain it.

[Paired answer traces](results/financial_packer_groq.jsonl) · [Deduplicated call trace](results/financial_packer_groq.calls.jsonl)

## Reproduce

Use the original PDFs and tokenizer listed in the [freeze protocol](DSPY_FINANCIAL_HOLDOUT.md). The prepared packets stay under the ignored data directory. The API key stays in its local secret file. The list price in the table is the recorded token-price estimate. The single execution per question supplies the same inference timing to both arms.

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
python3 financial_packer_eval.py prepare
python3 financial_packer_eval.py run --provider groq --key-file "$GROQ_KEY_FILE"
python3 financial_packer_eval.py report --provider groq
```
