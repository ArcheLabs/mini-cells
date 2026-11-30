# MINICELLS-NATURAL-ANSWER-GENERALIZATION-002

**LIMITATIONS_OBSERVED**

Completed historical regression, original single-Cell holdout subset, and independent answering holdout.

## Execution identity

- source_commit — ba3a667ea283098875fafbe9950ef715b68f66aa
- script_version_id — 376004096
- wheel_sha256 — 63bdfb34596902e0bc5d586f71427308aa2f6a1267ecd25aa56f9ed72b0adb55
- model_fingerprint — 08820287a91c2bc10f1fafe8b149dbf027ae51768530027c711dc240f7d53771
- tokenizer_fingerprint — 90e3e115a745594abd2167554dcf472ea00d4852465c03b5482309d9036f4c49
- config_sha256 — b99c19cdd75493abb6dfe0d5e991ebaac8d5af963b75c0ea2f73a6f496204341

See fixture_manifest.json for each frozen dataset fingerprint and source_comparison.json for the SDK trees.

## historical_regression

| Lane | Memory used | Strict EM | Normalized EM | Extraction | Containment | EOS | Over-generation | Complete and stopped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no_memory | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 |
| oracle_single_cell | 18/18 | 0/18 | 0/18 | 4/18 | 4/18 | 0/18 | 4/18 | 0/18 |
| current_runtime | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 | 0/18 |
| previous_runtime | 18/18 | 0/18 | 0/18 | 4/18 | 4/18 | 0/18 | 4/18 | 0/18 |

| Lane | Candidate Top-1 | Gold logp | Gold NLL | Margin |
|---|---:|---:|---:|---:|
| no_memory | 38.9% | -9.257 | 9.257 | -0.947 |
| oracle_single_cell | 61.1% | -7.828 | 7.828 | 0.025 |
| current_runtime | 38.9% | -9.257 | 9.257 | -0.947 |
| previous_runtime | 61.1% | -7.828 | 7.828 | 0.025 |

## original_holdout_single

| Lane | Memory used | Strict EM | Normalized EM | Extraction | Containment | EOS | Over-generation | Complete and stopped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no_memory | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 |
| oracle_single_cell | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 |
| current_runtime | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 |
| previous_runtime | 30/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 |

| Lane | Candidate Top-1 | Gold logp | Gold NLL | Margin |
|---|---:|---:|---:|---:|
| no_memory | 23.3% | -9.713 | 9.713 | -1.264 |
| oracle_single_cell | 50.0% | -7.945 | 7.945 | -0.076 |
| current_runtime | 23.3% | -9.713 | 9.713 | -1.264 |
| previous_runtime | 50.0% | -7.945 | 7.945 | -0.076 |

## unseen_holdout

| Lane | Memory used | Strict EM | Normalized EM | Extraction | Containment | EOS | Over-generation | Complete and stopped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no_memory | 0/84 | 0/84 | 0/84 | 0/84 | 0/84 | 0/84 | 0/84 | 0/84 |
| oracle_single_cell | 84/84 | 0/84 | 0/84 | 40/84 | 40/84 | 0/84 | 33/84 | 0/84 |
| current_runtime | 0/84 | 0/84 | 0/84 | 0/84 | 0/84 | 0/84 | 0/84 | 0/84 |
| previous_runtime | 84/84 | 0/84 | 0/84 | 40/84 | 40/84 | 0/84 | 33/84 | 0/84 |

| Lane | Candidate Top-1 | Gold logp | Gold NLL | Margin |
|---|---:|---:|---:|---:|
| no_memory | 22.6% | -15.302 | 15.302 | -1.091 |
| oracle_single_cell | 67.9% | -5.225 | 5.225 | 0.433 |
| current_runtime | 22.6% | -15.302 | 15.302 | -1.091 |
| previous_runtime | 67.9% | -5.225 | 5.225 | 0.433 |

## Archived Oracle comparison

Identical raw output 18/18. Identical candidate Top-1 verdict 18/18. Maximum absolute difference in candidate log probability 0.0630426.

## Independent holdout by question category

| Category | N | No Memory | Oracle Single-Cell | Current Runtime | Previous Runtime |
|---|---:|---:|---:|---:|---:|
| coreference | 21 | 0/21 | 0/21 | 0/21 | 0/21 |
| direct_recall | 21 | 0/21 | 0/21 | 0/21 | 0/21 |
| implicit_understanding | 21 | 0/21 | 0/21 | 0/21 | 0/21 |
| paraphrase | 21 | 0/21 | 0/21 | 0/21 | 0/21 |

## Primary paired outcome

- oracle_minus_no_memory — +0.0%, 95% CI [+0.0%, +0.0%]
- current_minus_no_memory — +0.0%, 95% CI [+0.0%, +0.0%]

See metrics.json for the full paired intervals by panel, question category, answer type and seed.
The three row files include raw output, candidate scores, token IDs and termination reason.
