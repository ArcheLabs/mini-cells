# Multi-Cell Developer MVP architecture and acceptance

## Architecture audit

| Responsibility | Source reused | MVP behavior |
|---|---|---|
| Backbone and configuration | `minicells_native/backend.py`, `model_assets.py`, and MoM revision `125038087b71b635c171cec857bd0f21d10955b6` | Versioned 1.3B model, 24 layers, four routed banks, one shared bank, native Top-2, frozen FP16 weights |
| Recurrent updates and short convolution | `Backbone.step`, native `mom_gated_deltanet`, `RecurrentExecution` | Uses the existing scoped execution profile for routing, convolution and recurrence |
| Portable state | `FullState`, `Cells`, `RevisionStore` | Safetensors, FP32 recurrence, shape/dtype/stride inventory, convolution and packed cursor; validates model identity and rejects ordinary attention/FFN cache in MVP archives |
| Empty state | Native Cache constructor | Lazily creates per-layer state on first write. An unwritten Cell has an independent empty cache |
| Write | `Cells.write`, native stream encoding and atomic rename | MVP resets document-local convolution and cursor at a new document boundary, preserves same-document history through chunk checkpoints, checks revision before commit |
| Joint Read All | `query.score_cells` and historical `FusionReader` | All Cells read the same layer input using separate caches. The fused output feeds the next layer |
| Ranking | MOM-MULTICELL-RESIDUAL-001's routed relative residual | Reuses its CUDA sidecar on actual Top-2 routed operands, remaps valid tokens, reduces banks before heads, tokens and layers. Native recurrence alone updates the working cache |
| Fusion | `FusionReader` and `hierarchical_equal` | Mixes routed plus shared outputs before one `o_norm` and `o_proj`. Uses fresh selected states for generation and preserves the current stable packing and convolution policy |
| Candidate probability | Teacher-forced continuation on the same selected reader | Scores each candidate with a fresh cache, separately from free generation |
| Registry | `CellManager`, `RevisionStore`, existing collection journal | Full-State by default with an explicit MVP entry point; stable export/import identity, fork lineage and atomic transaction |

The Preview previously permitted one explicit Cell and selected by rank even without a fitted threshold. Its Full-State write path continued the whole live Cache. The MVP adds its own query and document boundaries while preserving those historical code paths. The older Titans-style runtime under `src/minicells_runtime` does not implement this model.

## Acceptance and evidence

- Product acceptance runs with [one Kaggle script](../../research/projects/continual-learning/experiments/minicells-next-stage/kaggle_multicell_developer_mvp.py), one T4, Internet and the existing `GITHUB_TOKEN`. The script runs CPU checks, then launches a writer and a fresh reader. It records state hashes, checkpoint sizes, raw synthetic-task outputs, score drift, selection and fusion timings, GPU peak allocation and throughput.
- Fit abstention and cardinality on the same three development seeds. Replay the already observed evaluation fixture for regression and preserve the original evidence branch. Report rank recall, exact Cell selection, false acceptance, candidate probabilities with Oracle and empty-state controls, and generation Exact Match separately. This is development replay. Transfer from historical 340M to 1.3B remains to be measured.
- [M1-002B capacity evidence](https://github.com/ArcheLabs/mini-cells/tree/6ceab994ab4201da26eaac5086c90b30341c19b0/artifacts/experiments/minicells-m1-002b-reference-capacity/7f4181ce38e1) preserved 12/12 through 16 facts on the two-candidate reference task. This is a historical single-Cell result.
- [A3.4 functional evidence](https://github.com/ArcheLabs/mini-cells/tree/16104cb09716320c76c0af4618395bb4f2d7c7d0/artifacts/experiments/minicells-m1-002a-r1-a3-4-functional-impact/2fbb4dad15ef) recorded no strict correctness flips under its measured drift. Combined remained 6/12 and R1-A remains unpassed. R1-B and Capacity stay closed.
- MOM-MULTICELL-RESIDUAL-001 identifies Shared Read Output Norm as a candidate retrieval measure. Its forced routing on no-answer queries and prior QA EM of zero leave routing rejection and end-to-end generation open. MVP diagnostics report those outcomes independently from persistence and isolation.

## Joint reader acceptance

The T4 acceptance checks one bounded multi-chunk joint read after the three-Cell bundle is restored in a fresh process. It records native Top-2 choices and per-Cell, per-Bank, per-valid-token, per-head relative residuals. It compares the sidecar against the installed native FLA output and final recurrent state on each recorded routed and shared invocation. The historical tolerances remain output atol 5e-4 / rtol 2e-3 and final state atol 5e-5 / rtol 5e-4. The sidecar results are used only for scoring and diagnostics. The native kernel remains responsible for cache evolution.

Report pooled AUROC, within-query pairwise accuracy, Recall@1, Recall@2, MRR and score distributions before abstention. Report exact selection, no-answer rejection, candidate Log Probability and free-generation Exact Match separately. Residual ranking measures prediction agreement with the actual routed inputs. An answer-level causal effect requires its own evidence. The previously observed evaluation fixture remains a development replay and the 340M calibration does not transfer to the 1.3B checkpoint.
