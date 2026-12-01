# SDK MVP release decision

Publication remains blocked. Gates A and B passed on the frozen T4. Gate C is next in sequence and still requires a resolved scoring manifest and generation evidence.

| Gate | State |
| --- | --- |
| Baseline | BASELINE_FROZEN for Gate A and the recovered historical assets |
| A | INTEGRATION_PASS |
| B | MEMORY_REGRESSION_PASS |
| C | READY_FOR_SEPARATE_QUALITY_GATE. Scoring manifest unresolved. |
| D | WAIT_GATE_C |

The branch contains validation code and reports. Release readiness requires
all four gates, including human generation review. Existing scientific results
and earlier release tags retain their original provenance.
