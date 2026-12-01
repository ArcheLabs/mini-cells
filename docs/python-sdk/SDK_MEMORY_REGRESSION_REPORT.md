# SDK Memory Functional Regression — Gate B

**Final status: MEMORY_REGRESSION_PASS on T4.**

The source data and expected outcomes are frozen in the baseline manifest.
After Gate A passes, run the nine original Memory Bridge cases with original
write/query/target IDs and scoring. Historical positive margins are 2/9
for empty and 9/9 each for live, recurrent-only and full cache. Report the
paired margins without requiring cross-process numeric equality.

Run a separate 1.3B author/export/exit/import/read/write/read test. Verify
metadata and persistent state plus positive margins after recovery and
continued writes. The earlier smoke shows revision continuity, but does
not provide the required readback quality result.

Use the original 18 answerable Repair questions and maintain the six
no-answer controls as historical evidence. That run used Routed Relative
Residual. The first public regression run used Shared Read Output Norm.
Compare ranking metrics only with matching definitions and report scorer
differences explicitly.


## Initial Gate B execution

The launcher requires the immutable passing Gate A decision before running
any functional checks. Use [kaggle_gate_b.py](../../research/projects/continual-learning/experiments/minicells-sdk-integration-closure/kaggle_gate_b.py)
with Tesla T4, Internet and the existing GITHUB_TOKEN. The Bridge retry launcher
runs only the missing Bridge lane and reuses the verified Restore and
Multi-Cell decisions. A complete diagnostic may exit normally with gate B
marked FAIL in decision.json.

The Bridge harness uses the original nine cases and verifies write, query
and target IDs against the archived rows. The native scoring call retains
the historical single prefill and mean token log probability. The current
public SDK writes the recurrent-only arm. Live and full-cache lanes use
the same current frozen runtime. Every margin is paired with its historical
value and all three memory lanes require 9/9.

The 1.3B restore lane uses the first two original Bridge facts. It verifies a
positive margin before export, after new-process import, and for both old and
new facts after an additional write. Bundle digest, Cell ID, model and
tokenizer revision, state fields and revision continuity are checked.

The Repair lane uses the 18 original answerable questions, corresponding
documents and original two candidate strings. It reports 24-token outputs and
candidate margins for BASE, explicit and auto. It checks that the explicit
and auto answer reads execute exactly their selected Cell sets. Ranking uses
the original Recall@1, fractional Recall@2 and full coverage definitions.
The historical metric values and per-kind Oracle positive counts are the
non-regression floors. Public Shared Read Output Norm and the historical
Residual scorer are different. Report this comparison as an end-to-end
functional regression, with no inference that scorers are equivalent.
The six original no-answer rows remain archived outside this gate.

Gate C stays closed until Gate B passes. Historical free-generation quality
and the independent human sign-off are handled under Gate C.


## First T4 run results

| Check | Current | Historical reference |
| --- | ---: | ---: |
| Recall@1 | 0.6111 | 0.7222 |
| Recall@2 | 0.7500 | 0.8611 |
| Complete Coverage@2 | 0.6667 | 0.8333 |
| Explicit single-Cell positive margins | 7/9 | 8/9 |
| Explicit cross-Cell positive margins | 1/6 | 1/6 |
| Explicit distractor group positive margins | 3/3 | 3/3 |

The 1.3B Full-State import verified integrity and advanced revision 1 to 2.
Candidate margins were 19.1170 before export, 19.1082 after import, 18.9295
for the retained fact after the write and 14.6203 for the added fact. The
latter free-generation excerpt did not give the correct tag within its
budget. The passed restore gate is a candidate-scoring result.
All 18 Multi-Cell rows had valid execution lane selections. The public and
historical selector are different scorers. The measured end-to-end gap
does not establish the cause of the ranking or candidate margin regression.
For Hugo the historical explicit margin was +0.015625. The current R and
Java log probabilities tied at -3.339091, which misses the positive-margin condition.

Bridge stopped before scoring case 1 because its temporary file and final
stream file lived on different Kaggle mounts. The retry puts both files
inside the same scratch registry. It reads the previous decisions by
immutable commit and SHA-256. A Bridge pass cannot erase the measured
Multi-Cell failure.

[Original Gate B artifacts](https://github.com/ArcheLabs/mini-cells/tree/900251c3824c7ed87a1012cfda5dee8bf8e476e6/artifacts/experiments/minicells-sdk-memory-regression-24430f560079)

## Bridge retry and final Gate B decision

The retry completed all nine original Bridge cases. No errors remained in the
combined summary. All nine retry artifacts were verified against the published
lengths and SHA-256 values. Restore and Multi-Cell outcomes were carried forward
from the initial T4 run using the pinned evidence references.

| Bridge path | Positive margins | Mean margin | Largest absolute change from history |
| --- | ---: | ---: | ---: |
| No memory | 2/9 | -0.3248 | 0.0069 |
| Continuous cache | 9/9 | 3.3744 | 0.0123 |
| Recurrent-only | 9/9 | 3.3366 | 0.0035 |
| Full cache | 9/9 | 3.3744 | 0.0123 |

The continuous and full-cache margins were identical in every case. With
Bridge and Restore passed, the sole remaining Gate B failure is Multi-Cell
non-regression. Gate C remains closed.

Source review identified execution differences relevant to a paired follow-up.
The historical Repair path uses Routed Relative Residual and a single encoded
question-plus-answer-cue prefix. The current path uses Shared Read Output Norm
with the public prompt encoding. Historical candidate scoring feeds the
prefix and candidate prefix together. Current public scoring prefills the
question and answer cue separately, then feeds candidate tokens individually.
The measured result does not isolate the contribution of each difference.
A focused follow-up can hold the Cells and token IDs fixed while comparing
scorers, then hold the explicit Cell and candidates fixed while comparing the
two input schedules for the Hugo case (historical margin +0.015625, current 0).

[Bridge retry and combined decision](https://github.com/ArcheLabs/mini-cells/tree/00015d7fb2542732619e3d6ae725a1d911d4c8a5/artifacts/experiments/minicells-sdk-memory-regression-c4c9cc1354ec)

## Final production SDK recheck

All 18 original answerable Repair questions completed using the repaired public
SDK. Recall@1 was 0.7222, Recall@2 was 0.8611 and Complete Coverage@2 was
0.8333. Explicit positive-margin counts were 8/9 for single-Cell, 1/6 for
cross-Cell and 3/3 for distractor. Hugo's explicit margin returned to +0.03125.
The Bridge and Restore passes were carried forward by immutable reference.

[Final T4 decision and raw evidence](https://github.com/ArcheLabs/mini-cells/tree/614d9628f67ace1d496cb359b35972c61a7c178d/artifacts/experiments/minicells-sdk-multicell-recovery-2b46edc33ac3)
