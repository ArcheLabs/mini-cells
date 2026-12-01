# Native MoM SDK 0.1 acceptance report

**Release status: BLOCKED_GENERATION_QUALITY.**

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
  The T4 run installed the mom extra and used the pinned runtime dependencies.

## GPU acceptance protocol and review

Run the [Kaggle script](../../apps/mom-native-cells/kaggle_sdk_01.py) with Internet,
a Tesla T4 and the existing GITHUB_TOKEN secret. It narrows execution to one GPU,
records the checked-out source commit and runs the default 340M and designated
1.3B models. It publishes the curated evidence and verifies the resulting
GitHub branch head. Publication-only retry can consume a previously recovered
results directory via SDK01_RECOVERED_RESULTS.

| Gate | Report evidence | Current status |
| --- | --- | --- |
| A. Natural language | Paragraph ingestion and oracle answer record | Write passed. Answering fell short. |
| B. Stateful query | Input revision, readback generation and state hash | Commit passed. 1.3B surfaced the updated venue but misstated its relation. |
| C. Multiple Cells | Explicit A, B, A+B, automatic and two-Cell commit | Execution and commit passed. Two candidates only. |
| D. Portability | New process, bundle hash, imported revision and post-restore commit | Restore and continuation passed. 340M generation differed after restore. |
| E. Read-only | Repeated output, revision and state hashes | Passed for the recorded case on both models. |
| Generation quality | Matched BASE, single, explicit A+B and automatic A+B | Did not meet the release gate in the recorded outputs. |

Review answer correctness against the written notes, completeness, relevance,
repetition, and termination. Compare repeat and before/after-restore
records for meaningful changes in answers. Mark quality pass for the declared
scope only after that review. The automatic smoke does not assign a quality
pass.

[Historical MCE-001 FULL evidence](https://github.com/ArcheLabs/mini-cells/tree/016ab711e781063cbde0f431e61eef82527ccf12/artifacts/experiments/minicells-mvp-evaluation-001/bf8323653e57)
is the frozen reference. Its 35/48 routing result is below the 90% target and
applies to the historical evaluation selector. This implementation did not
rerun or reinterpret the frozen experiment.

## T4 run and output review

Kaggle completed both models in 636.97 seconds on Tesla T4 FP16 using PyTorch
2.11.0+cu130, Triton 3.6.0, FLA 0.2.2 and Transformers 4.51.3. All 13 listed files
match the published byte lengths and SHA-256 values. The run metadata lacks a
Kaggle Script Version ID. Source and artifact commits identify the evidence.
The wheel installed by Kaggle was built from the candidate source during the
run. The base image reported conflicts with unrelated Gradio and Diffusers
packages after installing the SDK's pinned dependencies.

| Check | 340M | 1.3B |
| --- | --- | --- |
| Cross-process import and update | Revision 3 restored, then advanced to 4 | Revision 3 restored, then advanced to 4 |
| Same-process read-only repeat | Identical output token IDs | Identical output token IDs |
| Before vs after restore | Different token IDs | Identical token IDs |
| Explicit vs auto dual | Identical token IDs | Identical token IDs |
| EOS termination | 0/12 | 0/12 |

All 24 outputs exhausted the 48-token budget. The 340M outputs were
fragmented across lanes, including the backbone-only baseline. For 1.3B,
BASE and A-only gave the wrong venue. B-only, explicit A+B and automatic A+B
named Redwood Hall, then repeated the answer. B-only also named the correct
venue, so the case does not establish a multi-Cell reasoning benefit.
After the update and restore, 1.3B mentioned Glass Pavilion but described
the team as located there rather than identifying it as the review venue.
The different 340M restore output leaves numerical equivalence unresolved
despite the successful state integrity and continuation checks.

This text review is a Codex audit. Independent human sign-off has not been
recorded. Keep release blocked and retain this run as engineering evidence.
The next diagnostic should compare frozen upstream continuation and SDK BASE
on the same checkpoint, tokenizer, tokens and generation parameters before
attributing the generation failure to the Cell mechanism.

[Original published T4 evidence](https://github.com/ArcheLabs/mini-cells/tree/db2a2dd6514036696bc5063ebf6791c69d3bd53f/artifacts/experiments/minicells-python-sdk-01-e5073fbed59a)
