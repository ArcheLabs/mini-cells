# MINICELLS-ASSOCIATIVE-RETRIEVAL-001

Development-only mechanism test for exact, typed second-hop retrieval from Full-State Cells.

## Frozen inputs

- Use the 24 Devon development groups, 48 queries and three seeds from MULTICELL-GENERALIZATION-001. Verify the development fixture hash before loading the model.
- Use MoM 1.3B FP16 on one Tesla T4 with the existing Full-State write path, joint Shared Read Output Norm and Hierarchical Equal reader.
- Keep the previously calibrated automatic selection rule and relative score gap of 0.00011653267697808038 as the baseline. Its published source is [the prior selection policy](https://github.com/ArcheLabs/mini-cells/blob/74980638f45caf8c1b8e42b59412085dd4146257/artifacts/experiments/minicells-multicell-generalization-001/f82ea6477657/selection_policy.json).
- Use the same Cell snapshots and prompt for every lane. The original holdout stays outside this run.

## Lanes

| Lane | Selection |
|---|---|
| Baseline | One joint Shared Norm ranking and the frozen top-two gap rule. |
| Proposed | The same joint ranking and top-ranked entry Cell. A query for a relay's morning signal follows the selected Cell's exact station-to-relay key to a Cell that states that relay's morning signal. A stripe query keeps the entry Cell alone. |
| Oracle | Use the annotated Cell set. |

Build the experimental relation index from the written fact texts. The query template identifies the subject and requested relation. The exact key comes from the selected entry Cell's indexed fact. Missing or ambiguous keys or targets keep only the entry Cell. Candidate answers, annotation roles and answer values are excluded from the Proposed selection inputs. The association mechanism covers these fixture templates and assumes explicit entity IDs.

## Measurement

Report first-hop recall, key accuracy and second-hop recall with counts and denominators. Report key accuracy and second-hop recall among correct first hops as well. Compare exact Cell-set selection, single-Cell over-expansion and candidate Top-1 for each lane, split by query type. Use the unchanged equal-length candidate scorer and count success only when the correct candidate beats every alternative. Retain per-candidate and per-token log probabilities.

A development mechanism pass requires unchanged first-hop recall, at least one correct first hop on dual queries, exact key and second-hop recovery on every correct dual entry, improved dual exact selection, preserved single exact selection and zero single-query over-expansion. Candidate QA is reported separately. The current run covers development evidence. Independent confirmation requires a new frozen holdout.

## Execution

Run [kaggle_associative_retrieval.py](kaggle_associative_retrieval.py) once in a Kaggle Notebook with Tesla T4, Internet and the existing GitHub publishing secret. The notebook records environment, protocol identity and development rows and publishes a verified result commit. The report keeps engineering completion and the development mechanism verdict separate.
