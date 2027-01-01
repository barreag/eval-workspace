# Cited calculation and DSPy prompt tuning

This experiment measures whether extracting cited inputs and calculating in code improves supported numeric answers. It then measures the added effect of DSPy instructions within that workflow.

## Paired arms

1. **Current prompt.** OpenAI gpt-oss-120b on Groq returns a number with excerpt IDs. Use the recorded top-five answer for FinanceBench, DocFinQA, and empty-evidence replays after verifying model ID, packet digest, and archived grade. Run the same original prompt on new FinQA cases.
2. **Handwritten + calculator.** The same model extracts numbers with verbatim quotes and excerpt IDs, and supplies an arithmetic expression. The runner checks each quote and number against its cited excerpt, and evaluates a restricted Decimal expression. Invalid evidence or calculation yields an abstention. The existing supported-answer grader scores the final value and citations.
3. **DSPy + calculator.** Same extraction schema, fixed transport instructions, validator, calculator, and grader as arm 2. MIPROv2 searches the extraction instructions with zero demonstrations at inference. Three candidates include the handwritten prompt. Seed 42, five trials, and one worker. The outcome metric gives one point for a correct value with accepted citations and zero otherwise.

## Samples

- The seven FinanceBench development packets provide three issuers for the optimizer's fit inputs and four separate issuers to select the prompt. Results on all seven describe development behavior. The three fit cases include an incomplete Ulta buyback packet, Activision's multi-page fixed asset turnover, and 3M's direct capex lookup.
- The existing twenty DocFinQA packets are a fixed, previously reported comparison. Eight cases have independently aligned full-filing citation labels. These cases did not enter prompt search.
- A new FinQA slice contains all nine scalar cases from two test issuers absent from the prior FinanceBench, FinQA development, DocFinQA replay, and FinRank holdout cohorts. It ranks sentences and column-labeled table rows on the supplied page using BM25 and retains the top five units. The existing grader matches the cited unit IDs to FinQA gold IDs. This slice evaluates evidence units on an already known page and is heavily concentrated in one issuer.
- Four archived DocFinQA questions also run with empty evidence to track attempts to answer without sources.

The procedure records wrong numeric answers, abstentions, format failures, latency and estimated list cost. The provider may reuse inputs. Per-arm recorded latency includes any retries and can repeat when two arms receive identical requests. The separate call log measures unique successful or schema-failed requests with known usage. The persisted result files do not contain credentials.

The quote checker verifies that the cited excerpt contains the stated words and number. It cannot independently establish that the number answers the question, that it came from the right fiscal column, or that the requested operation is the formula the model supplied. The historical file/page and source-fragment citation checks have similar limits, so review cases where the paired outcomes change.

The first development run exposed a calculator error on Activision's fixed asset turnover. Its extracted values and expression called for averaging two periods, and the calculator rejected the literal 2. The experiment was restarted with a regression test and fresh prompt selection after correcting the allowlist. With the fix, the calculator divided 6,489 by the average of 253 and 282, yielding 24.2579 and passing the original 24.26 check with both needed citations. Only the corrected run is used in the comparison.

On the DocFinQA Merck case, the filing excerpt contains both 319 and 88 in one sentence. The baseline returned the supported ratio 3.625. The extraction workflow copied the numbers correctly but repeated the sentence's introduction before the second number, so the second quote was not a verbatim span. It also requested multiplication by 100 for a ratio. The workflow abstained on the quote check before performing that calculation.

## Later validator revision

The [signed-citation repair and frozen financial holdout](DSPY_FINANCIAL_HOLDOUT.md) describe protocol 3. The protocol 2 experiment on this page used the original quote checker. Its results remain archived. The [local Qwen comparison](DSPY_LOCAL_QWEN_RESULTS.md) scores protocol 3 on the frozen holdout with the pinned 1.5B checkpoint.

## Reproduce

Prepare the frozen packets described in [the row-aware answer protocol](ANSWER_V2.md). Set up a separate environment for the pinned DSPy and Optuna packages. From the eval workspace, use a local secret file outside both Git repositories.

```sh
python3 -m venv ../.dspy-venv
../.dspy-venv/bin/python -m pip install -r requirements-dspy.txt
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
../.dspy-venv/bin/python dspy_eval.py --key-file "$GROQ_KEY_FILE"
python3 dspy_report.py --work-dir results/dspy --cohorts dev fresh
python3 -m unittest discover
```

For the archived protocol 2 commands, use the original evaluation source revision and its ignored `data/answer_eval/dspy` working directory. The current runner writes to `data/answer_eval/dspy-v3`. An unchanged run resumes from cached requests and graded cases.


The archived results cover FinanceBench development and the DocFinQA replay. To complete the remaining cohorts after the provider quota resets, reuse the ignored working directory from the original run or copy the archived files from `results/dspy` into it. Keep the frozen prompt and use the same provider model.

```sh
../.dspy-venv/bin/python dspy_eval.py --key-file "$GROQ_KEY_FILE" --cohorts new_finqa controls
python3 dspy_report.py
```
