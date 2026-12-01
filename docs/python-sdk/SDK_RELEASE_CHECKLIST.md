# Native MoM SDK MVP release checklist

| Gate | Status |
| --- | --- |
| Model, tokenizer, environment and historical dataset pinning | Frozen for Gate A |
| A: same-runtime public integration | INTEGRATION_PASS on T4. |
| B: nine-case bridge, 1.3B recovery and 18-question multi-Cell regression | MEMORY_REGRESSION_PASS on T4. |
| C: natural language quality and human review | READY_FOR_SEPARATE_QUALITY_GATE. Scoring manifest unresolved. |
| D: lifecycle, negative cases, installation, full CI and final candidate | WAIT_GATE_C |
| 340M compatibility | Earlier T4 smoke retained |
| Formal release | Blocked |

The existing [installation guide](installation.md), [quickstart](quickstart.md)
and [Python API](python-api.md) describe the current SDK. See the
[final gate record](SDK_RELEASE_DECISION.md).
