# SDK Memory Functional Regression — Gate B

**Status: WAIT_GATE_A.**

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
