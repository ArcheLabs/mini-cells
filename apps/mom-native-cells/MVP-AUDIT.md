# Multi-Cell Developer MVP architecture and acceptance

## Architecture audit

| Responsibility | Source reused | MVP behavior |
|---|---|---|
| Backbone and configuration | `minicells_native/backend.py`, `model_assets.py`, and MoM revision `125038087b71b635c171cec857bd0f21d10955b6` | Versioned 1.3B model, 24 layers, four routed banks, one shared bank, native Top-2, frozen FP16 weights |
| Recurrent updates and short convolution | `Backbone.step`, native `mom_gated_deltanet`, `RecurrentExecution` | Uses the existing scoped execution profile for routing, convolution and recurrence |
| Portable state | `FullState`, `Cells`, `RevisionStore` | Safetensors, FP32 recurrence, shape/dtype/stride inventory, convolution and packed cursor; validates model identity and rejects ordinary attention/FFN cache in MVP archives |
| Empty state | Native Cache constructor | Lazily creates per-layer state on first write. An unwritten Cell has an independent empty cache |
| Write | `Cells.write`, native stream encoding and atomic rename | MVP resets document-local convolution and cursor at a new document boundary, preserves same-document history through chunk checkpoints, checks revision before commit |
| Read All | `query.score_cells`, raw native `shared_o`, existing `SharedNorm` | Each Cell starts from the same prompt and its own fresh working cache. The scorer retains the original head/token/layer mean and chunk token weighting |
| Optional routed diagnostic | MOM-MULTICELL-RESIDUAL-001's FP32 prediction residual | Measures the existing sidecar recurrence on the actual routed inputs. Native kernel output alone drives the model |
| Fusion | `backend.fused_attention` | Runs each selected Cell's full native attention at the same layer and mixes those outputs in FP32 before the regular decoder residual. No model, Q/K L2 Norm, recurrence or router changes |
| Registry | `CellManager`, `RevisionStore`, existing collection journal | Full-State by default with an explicit MVP entry point; stable export/import identity, fork lineage and atomic transaction |

The Preview previously permitted one explicit Cell and selected by rank even without a fitted threshold. Its Full-State write path continued the whole live Cache. The MVP adds its own query and document boundaries while preserving those historical code paths. The older Titans-style runtime under `src/minicells_runtime` does not implement this model.

## Acceptance and evidence

- Product acceptance runs with [one Kaggle script](../../research/projects/continual-learning/experiments/minicells-next-stage/kaggle_multicell_developer_mvp.py), one T4, Internet and the existing `GITHUB_TOKEN`. The script runs CPU checks, then launches a writer and a fresh reader. It records state hashes, checkpoint sizes, raw synthetic-task outputs, score drift, selection and fusion timings, GPU peak allocation and throughput.
- The three independently populated benchmark seeds use disjoint development and holdout facts, entities and question wording. Fit one Shared Read Output Norm threshold on the development queries, freeze it, and evaluate the holdout once. Report rank recall, exact Cell selection, no-answer false acceptance, cross-Cell Exact Match, and generation Exact Match separately. Oracle Cell selection is scored alongside automatic selection. The fixture is small; it does not establish broad natural-language quality.
- [M1-002B capacity evidence](https://github.com/ArcheLabs/mini-cells/tree/6ceab994ab4201da26eaac5086c90b30341c19b0/artifacts/experiments/minicells-m1-002b-reference-capacity/7f4181ce38e1) preserved 12/12 through 16 facts on the two-candidate reference task. This is a historical single-Cell result.
- [A3.4 functional evidence](https://github.com/ArcheLabs/mini-cells/tree/16104cb09716320c76c0af4618395bb4f2d7c7d0/artifacts/experiments/minicells-m1-002a-r1-a3-4-functional-impact/2fbb4dad15ef) recorded no strict correctness flips under its measured drift. Combined remained 6/12 and R1-A remains unpassed. R1-B and Capacity stay closed.
- MOM-MULTICELL-RESIDUAL-001 identifies Shared Read Output Norm as a candidate retrieval measure. Its forced routing on no-answer queries and prior QA EM of zero leave routing rejection and end-to-end generation open. MVP diagnostics report those outcomes independently from persistence and isolation.
