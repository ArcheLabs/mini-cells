# Gate B-MC isolation report

Status: Phases A-E complete on the frozen Tesla T4. Phase F attribution recorded below.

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


## T4 findings

The historical combination reproduced all rank floors and per-case positive
margin verdicts. The fully public combination on the same frozen Cells
reproduced the previously observed failure counts. All 14 publication
artifacts were checked against the published byte lengths and SHA-256.

| Scorer | Prefix | Recall@1 | Recall@2 | Full coverage@2 | Single-Cell positive |
| --- | --- | ---: | ---: | ---: | ---: |
| Routed Residual | Historical | 0.7222 | 0.8611 | 0.8333 | 8/9 |
| Routed Residual | Public | 0.7222 | 0.7778 | 0.7222 | 7/9 |
| Shared Norm | Historical | 0.6111 | 0.7500 | 0.6667 | 8/9 |
| Shared Norm | Public | 0.6111 | 0.7500 | 0.6667 | 7/9 |

Each row covers both scoring schedules. The cross-Cell explicit count was
1/6 and the distractor group was 3/3 in all eight variants. At fixed
historical input, both scorers had the same Top-1 for 10/18 and the same
Top-2 set for 15/18. The coverage loss concentrated in single and cross-Cell
cases. Changing to the public prefix also reduced Recall@2 under Residual.
Shared Norm had the same aggregate ranking metrics under both prefixes.
That interaction matters when interpreting combined changes.

For Hugo, the historical prefix gave R -3.394672 and Java -3.410297
(margin +0.015625). The public prefix gave both -3.339091 (margin 0).
Each answer is a single token in this case. Changing only schedule did not
change the sign under either prefix. Phase D nonetheless observed different
target log probabilities in 59/72 candidate comparisons and differing
final cache fingerprints in 70/72, with final cursors matching in 72/72.
Those numeric differences did not change the reported aggregate gate counts.

The supported attribution is scorer regression for ranking, prompt regression
for the explicit margin, and scorer/prompt interaction on broader coverage.
The historical scorer plus historical prefix passed the frozen floors with
the public schedule. This regression set cannot establish a general ordering
of the two scoring mechanisms on unseen data.

[Original T4 evidence](https://github.com/ArcheLabs/mini-cells/tree/88d05f8945e508104b68f150ebfe660bfdcd2a86/artifacts/experiments/minicells-sdk-multicell-isolation-dbbf06d09054)
