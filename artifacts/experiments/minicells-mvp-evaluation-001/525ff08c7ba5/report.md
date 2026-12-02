# MCE001 FAST

**MEASURED**

Six matched channels completed.

| Lane | N | Extraction | Normalized EM | Candidate Top-1 | EOS |
|---|---:|---:|---:|---:|---:|
| base | 16 | 0.0% | 0.0% | 37.5% | 0.0% |
| text_oracle | 16 | 50.0% | 0.0% | 81.2% | 0.0% |
| cell_oracle | 16 | 31.2% | 0.0% | 50.0% | 0.0% |
| cell_restored | 8 | 37.5% | 0.0% | 37.5% | 0.0% |
| cell_oracle_2cell | 16 | 50.0% | 0.0% | 68.8% | 0.0% |
| cell_auto_2cell | 16 | 31.2% | 0.0% | 37.5% | 0.0% |

| Paired extraction comparison | Difference | Fact-bootstrap 95% CI |
|---|---:|---:|
| text_oracle_minus_base | +50.0% | [+25.0%, +75.0%] |
| cell_oracle_minus_base | +31.2% | [+12.5%, +56.2%] |
| cell_oracle_minus_text_oracle | -18.8% | [-50.0%, +12.5%] |
| cell_restored_minus_cell_oracle | +0.0% | [+0.0%, +0.0%] |
| cell_auto_2cell_minus_cell_oracle_2cell | -18.8% | [-37.5%, +0.0%] |

- native_memory — DEVELOPMENT_SIGNAL

- portability — DEVELOPMENT_SIGNAL

- addressing — DEVELOPMENT_LIMITATION

Routing accuracy — 68.8%.
Conditional answering accuracy — 0.45454545454545453.
End-to-end extraction accuracy — 31.2%.
Restored matching state — 8/8.
Human extraction review — PENDING_HUMAN_REVIEW.
Compare Native Cell against BASE for evidence of new knowledge, and against TEXT-ORACLE for reference. Compare the restored outcome with the same pre-export question before interpreting portability. Compare automatic routing with its matched two-Cell Oracle before assigning a retrieval failure. See metrics.json for paired intervals and results by question type. See backbone_limitations.json for the inherited runtime limitations.
