# Native MoM SDK 0.1 acceptance report

**Release status: BLOCKED_PENDING_GPU_AND_GENERATION_REVIEW.**

## Local engineering evidence

- The full Native MoM fixture suite and targeted core, HybridCLM and integration
  tests passed with the known seed-registry guard deselected. The run reported
  69 passed and two subtests passed.
- The new fixture checks exact input-only state, candidate isolation, EOS and
  budget termination, generation failure, second-Cell commit failure, interrupted
  transaction recovery, legacy read-only, calibration, resumed writes and transfer.
- On main, the unchanged seed registry SHA-256 starts with 08ff76ae6ef7 while the
  guard expects d86da9656ef1. The broader suite also targets retired files under
  research/validations. Those checks are outside the SDK candidate test scope.
- The candidate wheel and sdist were built from the root project. The package
  check installs the wheel outside the repository with provisioned CPU
  dependencies and verifies the public imports, metadata and license files.
  Full resolution of the CUDA optional dependencies is a GPU acceptance task.

## GPU acceptance protocol and review

Run the [Kaggle script](../../apps/mom-native-cells/kaggle_sdk_01.py) with Internet,
a Tesla T4 and the existing GITHUB_TOKEN secret. It narrows execution to one GPU,
records the checked-out source commit and runs the default 340M and designated
1.3B models. It publishes the curated evidence and verifies the resulting
GitHub branch head. Publication-only retry can consume a previously recovered
results directory via SDK01_RECOVERED_RESULTS.

| Gate | Report evidence | Current status |
| --- | --- | --- |
| A. Natural language | Paragraph ingestion and oracle answer record | Pending T4 and review |
| B. Stateful query | Input revision, readback generation and state hash | Pending T4 and review |
| C. Multiple Cells | Explicit A, B, A+B, automatic and two-Cell commit | Pending T4 and review |
| D. Portability | New process, bundle hash, imported revision and post-restore commit | Pending T4 and review |
| E. Read-only | Repeated output, revision and state hashes | Pending T4 and review |
| Generation quality | Matched BASE, single, explicit A+B and automatic A+B | Pending human review |

Review answer correctness against the written notes, completeness, relevance,
repetition, and termination. Compare repeat and before/after-restore
records for meaningful changes in answers. Mark quality pass for the declared
scope only after that review. The automatic smoke does not assign a quality
pass.

[Historical MCE-001 FULL evidence](https://github.com/ArcheLabs/mini-cells/tree/016ab711e781063cbde0f431e61eef82527ccf12/artifacts/experiments/minicells-mvp-evaluation-001/bf8323653e57)
is the frozen reference. Its 35/48 routing result is below the 90% target and
applies to the historical evaluation selector. This implementation did not
rerun or reinterpret the frozen experiment.
