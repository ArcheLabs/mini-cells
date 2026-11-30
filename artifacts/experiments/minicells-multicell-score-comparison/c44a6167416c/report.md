# MoM 1.3B Matched Cell Scoring

**PASS**

SHARED_ADVANTAGE_REPRODUCED on a frozen 96-group transfer replay.

Review the paired ranking effects before considering a separate calibration study.

## Matched scoring results

| Metric | 340M Shared | 340M Routed | 1.3B Shared | 1.3B Routed | Shared − Routed, 1.3B |
|---|---:|---:|---:|---:|---:|
| Pooled AUROC | 0.8233 | 0.7696 | 0.8047 | 0.6984 | +0.1063 |
| Within-query pairwise | 0.9760 | 0.8514 | 0.9389 | 0.8528 | +0.0861 |
| Recall@1 | 1.0000 | 0.5026 | 1.0000 | 0.5156 | +0.4844 |
| Recall@2 | 0.9401 | 0.8724 | 0.8750 | 0.8750 | +0.0000 |
| Full coverage@2 | 0.8802 | 0.7474 | 0.7500 | 0.7500 | +0.0000 |
| MRR | 1.0000 | 0.7509 | 1.0000 | 0.7578 | +0.2422 |

- Within-query pairwise paired fact-group 95% CI — [0.08016304347826086, 0.09103260869565222]
- Pooled AUROC paired fact-group 95% CI — [0.10124826388888886, 0.11125347222222215]

Ranking uses the already observed 340M fixture as a 1.3B transfer replay.
The 96 no-answer queries contribute negative labels to pooled AUROC.
Abstention, cardinality, and generation were not evaluated. No selector was calibrated.
