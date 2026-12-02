# MCE001 FULL

**MEASURED**

Six matched channels completed.

| Lane | N | Extraction | Normalized EM | Candidate Top-1 | EOS |
|---|---:|---:|---:|---:|---:|
| base | 84 | 0.0% | 0.0% | 22.6% | 0.0% |
| text_oracle | 84 | 59.5% | 0.0% | 70.2% | 0.0% |
| cell_oracle | 84 | 23.8% | 0.0% | 46.4% | 0.0% |
| cell_restored | 48 | 27.1% | 0.0% | 56.2% | 0.0% |
| cell_oracle_2cell | 48 | 43.8% | 0.0% | 66.7% | 0.0% |
| cell_auto_2cell | 48 | 35.4% | 0.0% | 56.2% | 0.0% |

| Paired extraction comparison | Difference | Fact-bootstrap 95% CI |
|---|---:|---:|
| text_oracle_minus_base | +59.5% | [+43.5%, +75.6%] |
| cell_oracle_minus_base | +23.8% | [+11.8%, +37.8%] |
| cell_oracle_minus_text_oracle | -35.7% | [-56.6%, -14.5%] |
| cell_restored_minus_cell_oracle | +0.0% | [+0.0%, +0.0%] |
| cell_auto_2cell_minus_cell_oracle_2cell | -8.3% | [-20.8%, +0.0%] |

- native_memory — PENDING_HUMAN_REVIEW

- portability — PENDING_HUMAN_REVIEW

- addressing — PENDING_HUMAN_REVIEW

Routing accuracy — 72.9%.
Conditional answering accuracy — 0.42857142857142855.
End-to-end extraction accuracy — 35.4%.
Restored matching state — 48/48.
Human extraction review — PENDING_HUMAN_REVIEW.
Compare Native Cell against BASE for evidence of new knowledge, and against TEXT-ORACLE for reference. Compare the restored outcome with the same pre-export question before interpreting portability. Compare automatic routing with its matched two-Cell Oracle before assigning a retrieval failure. See metrics.json for paired intervals and results by question type. See backbone_limitations.json for the inherited runtime limitations.
