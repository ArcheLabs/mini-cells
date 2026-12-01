# SDK Memory Functional Regression — Gate B

**Status: Gate A passed. Gate B harness ready for real T4.**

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
Residual. Current public automatic addressing uses Shared Read Output Norm.
Compare ranking metrics only with matching definitions and report scorer
differences explicitly.


## Gate B execution

The launcher requires the immutable passing Gate A decision before running
any functional checks. Use [kaggle_gate_b.py](../../research/projects/continual-learning/experiments/minicells-sdk-integration-closure/kaggle_gate_b.py)
with Tesla T4, Internet and the existing GITHUB_TOKEN.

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
