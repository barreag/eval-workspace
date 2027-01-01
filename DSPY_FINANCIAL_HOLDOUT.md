# Signed citations and the frozen financial holdout

## Validator repair

The original checker read `Operating loss (237)` as positive 237. It accepted the sign-inverted operand and rejected the signed value. The checker now parses the full accounting token and requires that the complete token lies within the verbatim quote. It rejects positive 237, accepts negative 237, and rejects a quote that omits the sign or closing parenthesis. It preserves explicit percent signs and checks that the operand's numeric unit agrees with the quote.

The contract-based validator covers fiscal-year lookups, signed changes, revenue growth, and margins in recognizable annual table layouts. It binds each operand to the requested metric, period, unit and signed value in the same cited cell. It checks the final operation and requested scale using those verified inputs. For example, it rejects a net-loss cell in an operating-loss answer even when the two cells contain the same number. It also rejects copying a figure from the wrong year column, omitting a required USD scale conversion, or negating a signed result without justification from the requested operation.

A contract encodes information stated in the runtime question and the filing currency. Reference answers, page offsets and reviewed source values are separate scoring labels. The validator abstains when the explicit row, year or unit cannot be recovered from the cited packet. The broader legacy DSPy cohorts still get the signed-number check. Full metric, period and final calculation checks require a supported contract and recognizable annual table evidence. The validator currently supports USD scale conversions and percentages. It does not resolve arbitrary metric synonyms, fiscal quarters or visually ambiguous tables.

## Offline regression audit

Rechecking saved DSPy answers required zero model calls. Two previously accepted positive operands now fail the sign check.

- On the 3M capex development question, the model extracted positive 1,577 from a cash-flow row that reported (1,577). The benchmark expected a positive spending magnitude. A sound answer needs to cite the negative operand and explicitly compute the positive magnitude. The saved answer omitted that step, so the new validator abstains.
- The saved Arista Networks response on DocFinQA also becomes an abstention. Its old response already failed the supported-answer check.

This is a change in the validator's decision on saved responses. It is not a fresh DSPy benchmark. The prior results and prompt remain archived.

## Frozen independent benchmark

The manifest contains 21 questions across seven issuers excluded from the prior FinanceBench, FinQA, DocFinQA, FinRank and Ford holdout cohorts. Each issuer contributes three questions from its full FY2024 filing. The questions include nine lookups, six signed changes, three growth calculations, and three margins. Eight requested results are percentages, including a reported negative percentage. The answer set also includes negative amounts, changes over several years, and conversions between USD thousands, millions and billions.

[Source URLs, PDF hashes, questions and labels](dspy_financial_holdout.json)

Manifest SHA-256 `e5907be76d2d1350f024f35d3a56933080da66d7cae9421b22ea042d4001a638`.

The freeze was checked without any answer-model calls. All 21 questions build nonempty lexical packets within the 768-token budget. The source check confirms that the frozen pages contain the signed annotated operands. The dates and values were read from the source tables before scoring. Because the cases are authored and the seven issuers are a small clustered sample, report results by issuer as well as by question.

### Planned comparisons

1. For an independent **packer** comparison, hold the model, original answer prompt, lexical top five, answer policy and grader fixed. Compare packets from `retrieval-lab` at `320b808fae990c97dd2b1e957508d16fef9a9429` with the corrected packer at `b1558cab62925c7d5a950976ed76949a1aae0426`. Both variants use these exact PDF files and labels. Report packet completeness and supported answers before considering promotion.
2. For the **DSPy** comparison, freeze the prompt on development data before opening this cohort to inference. Keep the corrected packer fixed across direct generation, the handwritten calculator and the DSPy-tuned calculator. Apply the shared holdout grader to all three arms. Compare supported correct answers, wrong numeric answers, abstentions, latency and cost. Report cases where evidence could not be resolved by the strict validator.

For supported credit, the answer needs the right value at the labeled precision and the requested unit convention, plus cited excerpts that contain the signed operand cells on the labeled source pages. The automatic check is conservative. Review disagreement cases against the original PDF, including otherwise valid alternate disclosures. Keep the manifest out of DSPy proposal and validation examples.

### Verify the freeze offline

Download each source URL in the manifest to `data/dspy_holdout/<ticker>.pdf`. These source files are ignored by Git. Use the PDF parser and tokenizer environment described in the [graph fallback protocol](GRAPH_FALLBACK.md).

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
python3 dspy_financial_holdout.py
python3 -m unittest discover
```

The new cohort is opt-in as `financial_holdout` in `dspy_eval.py`. The new validator uses protocol 3 and a separate `data/answer_eval/dspy-v3` directory. Holdout traces include hashes for the manifest and the packer, and resume rejects a mix of revisions. Run the paired packer arms in separate working directories with the appropriate retrieval source on `PYTHONPATH`. The separate [direct-answer packer comparison](FINANCIAL_PACKER_HOLDOUT_RESULTS.md) scored the frozen cohort without invoking DSPy.

### Compare protocol 3 with the saved direct baseline

The rerun selects a prompt using the existing development cases, then runs the handwritten and selected extraction prompts on the unchanged holdout. `--replay-packer-baseline` reuses the recorded direct Groq answers only when the baseline archive, direct prompt template, served model, case, rendered packet digest, and grade match. The saved baseline is opened after prompt selection. Holdout rows bind the prompt and baseline fingerprints so a resumed report cannot mix versions.

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
../.dspy-venv/bin/python dspy_eval.py --key-file "$GROQ_KEY_FILE" \
  --delay 6 --cohorts financial_holdout --replay-packer-baseline
python3 dspy_report.py --work-dir data/answer_eval/dspy-v3 --cohorts financial_holdout
```

The request cache preserves completed responses across interruption. A long provider retry interval stops the run at that point. Use the same command and working directory after the quota window.

### Compare on local Qwen

Run the pinned Qwen2.5-1.5B-Instruct Q4_K_M checkpoint from `data/answer_eval/qwen.gguf` on a loopback llama.cpp server, with at least 2,048 context tokens per slot. With the server ready on port 18129, run the local comparison from this repository in the DSPy 3.2.1 environment with the PDF parser and tokenizer installed.

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
../.dspy-venv/bin/python dspy_local_eval.py --port 18129
python3 dspy_report.py --work-dir data/answer_eval/dspy-v3-local-qwen15 --cohorts financial_holdout
```

The direct baseline generates an answer and excerpt IDs. The calculator arms generate quoted operands and an expression, then the validator checks the citations before computing the answer. All three use the same checkpoint, schema-constrained generation, output token ceiling, frozen packets and answer grader. The optimizer also uses Qwen for instruction proposals. It only selects on the original development split. The runner saves the selected prompt and caches completed local requests independently of the hosted replay.

The completed local comparison is in [DSPY_LOCAL_QWEN_RESULTS.md](DSPY_LOCAL_QWEN_RESULTS.md). All three local arms scored **0/21** supported answers. DSPy kept the handwritten prompt after every selection trial scored 0/4.
