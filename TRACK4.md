# Track 4: Lazy Docling packing and PageIndex/GraphRAG fusion

This round implements the two follow-ups from Track 3:
1. **Scout, then zoom:** keep fast `PyMuPDF` + `slot` search, then run Docling only on the final ranked pages before packing.
2. **PageIndex as GraphRAG:** use the filing tree and deterministic `Note N` cross-references as extra voters beside `FieldBM25`, never as a hard gate. Optional `bge-small` FAISS remains a third voter.

FinanceBench `selection` and `test` stay **strictly sealed**. Tuning, if any, uses development traces only.

## Frozen baseline (`B0`)

Same scorecard as [TRACK3.md](TRACK3.md): FinanceBench `dev` (`n=62`), `PyMuPDF` raw + `slot`, **86.56% Recall@5**, **52/62 Complete@5**, **0.661 MRR@5**, **0.706 nDCG@5**. Archives in `results/router_dev.jsonl` are never mutated.

## Arms

| Arm | Search | Packing text | Question isolated |
|---|---|---|---|
| `B0` | `PyMuPDF` + `slot` | `PyMuPDF` page text | Frozen baseline parity |
| `G_note` (`--arm graph`) | `slot` + distinctive `Note N` hops | `PyMuPDF` | Always-on GraphRAG hops alone |
| `G_tree` (`--arm graph-tree`) | `G_note` + PageIndex tree RRF (`tree_weight=0.20`) | `PyMuPDF` | Soft tree fusion on top of hops |
| `G_hybrid` (`--arm graph-hybrid --embedder bge-small`) | `G_tree` fused with FAISS on graph candidates | `PyMuPDF` | Graph + BM25 + FAISS voters |
| `L_docling` | `G_note` page IDs | Docling text overlaid on those pages only | Lazy high-res packing |

`G_note` inserts at most one hop page, and only when the hop's opening lines share at least two distinctive query terms and beat the last ranked page on that overlap. TOC pages are ignored when indexing note openings.

## Promotion criteria

- Primary KPI: Recall@5 and Complete@5 versus `B0`.
- Guardrail: no drop in Complete@5, paired company-clustered bootstrap 95% CI (10,000 draws, seed 42).
- Report parse/query latency and whether lazy Docling changes packed evidence on the cached 2-filing Docling slice.
- Keep `selection`/`test` sealed unless a candidate beats `B0` on `dev` without a Complete@5 regression.

## Reproduce

```sh
export PYTHONPATH=../retrieval-lab:../eval-skill/scripts
python3 track4_eval.py eval-dev
python3 track4_eval.py eval-pack
python3 track4_eval.py time-lazy-docling   # optional Docling venv; CPU cost check
python3 track4_report.py > TRACK4_RESULTS.md
python3 -m unittest discover -v
```
