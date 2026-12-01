# SDK MVP release decision

Publication remains blocked. The current integration gate has no T4
measurement. The historical release candidate remains BLOCKED_GENERATION_QUALITY.

| Gate | State |
| --- | --- |
| Baseline | BASELINE_FROZEN for Gate A and the recovered historical assets |
| A | Harness implemented. T4 pending. |
| B | WAIT_GATE_A |
| C | WAIT_GATE_B. Scoring manifest unresolved. |
| D | WAIT_GATE_C |

The branch contains validation code and reports. Release readiness requires
all four gates, including human generation review. Existing scientific results
and earlier release tags retain their original provenance.
