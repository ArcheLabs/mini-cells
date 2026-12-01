# Gate B-MC isolation report

Status: harness implemented. Frozen Tesla T4 run pending.

Inputs are the original Repair fixture, holdout query rows and metrics,
verified against the existing dataset manifest before use. The 18 answerable
cases define every acceptance denominator. The six original no-answer controls
are reported separately without calibrating or changing selection.

## Execution and evidence

1. Phase A imports the original Repair SDK package from commit
   f782c676b71fed5544f7102b4589c57826c2e851. Its original writer creates the
   benchmark Cells once with the recorded UUID mappings. Its original scorer,
   encoding, FusionReader, candidate scorer and total-log-probability margin
   establish the replay baseline on the frozen T4 and fixed L2 Norm profile.
   Every archived positive/nonpositive decision and the historical aggregate
   metrics must reproduce. Any failure stops the diagnostic before attribution.
2. Phase B collects Routed Relative Residual and Shared Read Output Norm from
   a single joint read per prompt encoding. Rank and Top-2 use original UUID
   tie-breaking. There is no rejection, calibration or cardinality control in
   this comparison.
3. Phase C compares historically encoded and public encoded inputs using the
   same original candidate schedule and explicit Cells. It measures the
   nine single-Cell cases first, then the remaining nine answerable cases.
4. Phase D keeps each encoding's full token stream unchanged while switching
   between the two actual candidate scoring helpers. For the historical
   encoding the segmented arm changes the cut only. It compares initial
   states, cursors, recurrent and convolution fingerprints, target positions
   and individual log probabilities.
5. Phase E reports all eight combinations on the same archived cases.
   Oracle candidates use explicit gold Cells. Automatic candidates use the
   ranker's Top-2 result. The diagnostic includes factor contrasts and a
   focused comparison of Hugo's explicit candidate margin.

Persistent revisions, Cell state hashes and archive digests are checked
between phases. The same historical reader drives every controlled arm.
Source review found the current reader adds a layer context hook, which has
no caller in these paired lanes. The frozen current combination captures
public scoring, encoding and schedule on the historical write state.
The report also checks whether that combination reproduces the published
current counts. A remaining mismatch needs follow-up before attributing the
full production regression.

[Independent Kaggle entry](../../research/projects/continual-learning/experiments/minicells-sdk-integration-closure/kaggle_multicell_isolation.py)
requires Tesla T4, Internet and the existing GITHUB_TOKEN. It records source
identity and publishes raw JSON, per-case traces and SHA-256 manifests using
the existing result publisher. Gate B remains failed pending recovery.
