# MINICELLS-MULTICELL-GENERALIZATION-001

**PASS**

Completed one frozen holdout pass with Full Read, Oracle and Automatic.

Interpret selection, candidate discrimination and generation separately.

## Frozen holdout

| Query type | N | Exact automatic selection | Recall@1 | Recall@2 | Full Coverage@2 | Candidate Top-1 Full / Oracle / Auto | Free-generation EM Full / Oracle / Auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| overall | 72 | 35/72 | 98.6% | 75.0% | 50.0% | 21 / 40 / 21 | 0 / 0 / 0 |
| single | 36 | 35/36 | 97.2% | 100.0% | 100.0% | 14 / 14 / 14 | 0 / 0 / 0 |
| dual | 36 | 0/36 | 100.0% | 50.0% | 0.0% | 7 / 26 / 7 | 0 / 0 / 0 |

QA counts use the row's denominator. Paired contrasts are in metrics.json.
