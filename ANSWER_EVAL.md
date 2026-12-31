# Top-five versus top-15 answer evaluation

Run the same slot-reserved router on both arms. One arm can draw excerpts
from its first five units and the other from its first 15. Both get the same
768-token evidence cap, query, passage construction, selection algorithm,
Qwen2.5-0.5B-Instruct Q4_K_M checkpoint, and greedy generation settings.
The packer scores windows once against the same fixed pool before restricting
eligibility. Model outputs can answer with cited excerpts or abstain.

- **Fresh companies.** One deterministic numeric case per ticker from the
  DocFinQA test split, joined by normalized question to official FinQA test
  evidence and answers. Exclude tickers in FinanceBench or the FinQA dev
  archive. Use 460-word units from the full filing text because this export
  lacks physical page offsets. Annual-report PDF retrieval was unavailable.
- **Physical pages.** Use the frozen FinanceBench dev files and the archived
  page labels. A fixed hash orders numeric cases within two slices. Take
  up to four incomplete and six complete cases from the archived slot arm.
  This targeted development replay is descriptive.
- **Abstention controls.** Repeat a small fixed set of fresh questions with
  empty excerpts. Any substantive answer on these controls lacks supplied
  evidence, even if its value happens to match the public answer.

Primary outcome is the fraction of questions with a correct numeric answer
and verified citations on the **same** response. Score numerical correctness
against the FinQA/FinanceBench display answer with half a display-unit of
rounding tolerance. Report numeric correctness separately from citation
checks, abstention, candidate evidence coverage, packed evidence coverage,
and p95 latency. A correct value with unverifiable citations earns no primary
credit. The automatic citation check is conservative and depends on label
matching. No LLM judge or answer labels enter retrieval or generation.

The original 1.5B configuration took 44 seconds for a 1,011-token smoke
prompt. Before scoring benchmark cases, the CPU run was fixed at 0.5B and
768 evidence tokens so the entire paired sample could run locally.
