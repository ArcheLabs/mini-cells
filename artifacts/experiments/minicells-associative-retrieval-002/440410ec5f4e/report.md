# MINICELLS-ASSOCIATIVE-RETRIEVAL-002

## Executive Summary

Status **PASS**. Completed all 180 frozen holdout queries.

## Experiment Identity

- source_commit — f4c2c919c1aa24a5b81f2717074caf76c422b673
- script_version_id — 375770044
- execution_bundle_sha256 — ebc3c0cb29256c4c701d5d02d0d2b321e5fa7b0886eca99ccf533c6ed1e37b40
- experiment_script_sha256 — f353ce6807407773b29f9901fe33ae989d8d7c9bd32baeb75391f59ae3d61c34
- dataset_generator_sha256 — 461c2614f1d12dd662225327ae153e598e3479e6c0367f85f2440bc1787030ee
- wheel_sha256 — 507507698f76591e8e274bc077e44272496e7e7f3a9d6082597038b70165de75
- A_fixture_sha256 — 24ac3e49db99e82348d61d95b0600711bd962900ae430de62029cb569fc27cb2
- B_fixture_sha256 — a857cdf52e1814dca505b5d77ad6bb45dea18a117c1663849dcc4eb1379a70bf
- annotations_sha256 — 06d5ad79b1290437dfb87f6179c61d45f77ab0eb7af580f376657afd491ccffa

## Dataset Independence

See fixture_manifest.json for the audit of canonical fixtures, entity IDs, keys and facts.

## Model and Environment

MoM 1.3B FP16 on one Tesla T4. See environment.json and tokenizer_preflight.json.

## Frozen Retrieval Protocol

Joint Shared Read Output Norm, the 001 Top-2 gap baseline and the 001 exact typed relation path.

## A Dataset Results

Class verdict **PASS**. Proposed single exact 60/60 (100%) [100%, 100%]. Proposed dual exact 59/60 (98.3%) [95%, 100%].

## B Dataset Results

Class verdict **PASS**. Proposed single exact 29/30 (96.7%) [90%, 100%]. Proposed dual exact 29/30 (96.7%) [90%, 100%].

## First-hop Analysis

| Metric | A | B |
|---|---:|---:|
| single.first_hop | 60/60 (100%) [100%, 100%] | 29/30 (96.7%) [90%, 100%] |
| dual.first_hop | 59/60 (98.3%) [95%, 100%] | 29/30 (96.7%) [90%, 100%] |
| association.first_hop_miss | 1/60 (1.67%) [0%, 5%] | 1/30 (3.33%) [0%, 10%] |

## Association Key Analysis

| Metric | A | B |
|---|---:|---:|
| association.key_accuracy | 59/59 (100%) [100%, 100%] | 29/29 (100%) [100%, 100%] |
| association.key_missing | 1/60 (1.67%) [0%, 5%] | 1/30 (3.33%) [0%, 10%] |
| association.key_ambiguous | 0/60 (0%) [0%, 0%] | 0/30 (0%) [0%, 0%] |
| association.key_incorrect | 0/60 (0%) [0%, 0%] | 0/30 (0%) [0%, 0%] |

## Second-hop Analysis

| Metric | A | B |
|---|---:|---:|
| association.second_hop_recall | 59/59 (100%) [100%, 100%] | 29/29 (100%) [100%, 100%] |
| association.second_hop_miss_given_entry | 0/59 (0%) [0%, 0%] | 0/29 (0%) [0%, 0%] |
| association.target_missing | 0/60 (0%) [0%, 0%] | 0/30 (0%) [0%, 0%] |
| association.target_ambiguous | 0/60 (0%) [0%, 0%] | 0/30 (0%) [0%, 0%] |

## Exact Cell-set Accuracy

| Metric | A | B |
|---|---:|---:|
| single.baseline_exact | 60/60 (100%) [100%, 100%] | 29/30 (96.7%) [90%, 100%] |
| single.proposed_exact | 60/60 (100%) [100%, 100%] | 29/30 (96.7%) [90%, 100%] |
| single.oracle_exact | 60/60 (100%) [100%, 100%] | 30/30 (100%) [100%, 100%] |
| dual.baseline_exact | 0/60 (0%) [0%, 0%] | 0/30 (0%) [0%, 0%] |
| dual.proposed_exact | 59/60 (98.3%) [95%, 100%] | 29/30 (96.7%) [90%, 100%] |
| dual.oracle_exact | 60/60 (100%) [100%, 100%] | 30/30 (100%) [100%, 100%] |

## Over-expansion and Miss Analysis

| Class / lane | Single over | Dual over | Extra cells per query | Single query / cell miss | Dual query / cell miss |
|---|---:|---:|---:|---:|---:|
| A / baseline | 0/60 (0%) [0%, 0%] | 1/60 (1.67%) [0%, 5%] | 1/120 (0.00833) [0, 0.025] | 0/60 (0%) [0%, 0%] / 0/60 (0%) [0%, 0%] | 60/60 (100%) [100%, 100%] / 60/120 (50%) [50%, 50%] |
| A / proposed | 0/60 (0%) [0%, 0%] | 1/60 (1.67%) [0%, 5%] | 1/120 (0.00833) [0, 0.025] | 0/60 (0%) [0%, 0%] / 0/60 (0%) [0%, 0%] | 1/60 (1.67%) [0%, 5%] / 2/120 (1.67%) [0%, 5%] |
| A / oracle | 0/60 (0%) [0%, 0%] | 0/60 (0%) [0%, 0%] | 0/120 (0) [0, 0] | 0/60 (0%) [0%, 0%] / 0/60 (0%) [0%, 0%] | 0/60 (0%) [0%, 0%] / 0/120 (0%) [0%, 0%] |
| B / baseline | 0/30 (0%) [0%, 0%] | 1/30 (3.33%) [0%, 10%] | 2/60 (0.0333) [0, 0.0833] | 1/30 (3.33%) [0%, 10%] / 1/30 (3.33%) [0%, 10%] | 30/30 (100%) [100%, 100%] / 31/60 (51.7%) [50%, 55%] |
| B / proposed | 0/30 (0%) [0%, 0%] | 1/30 (3.33%) [0%, 10%] | 2/60 (0.0333) [0, 0.0833] | 1/30 (3.33%) [0%, 10%] / 1/30 (3.33%) [0%, 10%] | 1/30 (3.33%) [0%, 10%] / 2/60 (3.33%) [0%, 10%] |
| B / oracle | 0/30 (0%) [0%, 0%] | 0/30 (0%) [0%, 0%] | 0/60 (0) [0, 0] | 0/30 (0%) [0%, 0%] / 0/30 (0%) [0%, 0%] | 0/30 (0%) [0%, 0%] / 0/60 (0%) [0%, 0%] |

## Candidate QA

| Class / query / lane | Candidate Top-1 | Mean margin |
|---|---:|---:|
| A / dual / baseline | 16/60 (26.7%) [16.7%, 38.3%] | -77.9688/60 (-1.3) [-1.7, -0.891] |
| A / dual / oracle | 39/60 (65%) [53.3%, 76.7%] | 30.9688/60 (0.516) [0.224, 0.84] |
| A / dual / proposed | 39/60 (65%) [53.3%, 76.7%] | 30.3906/60 (0.507) [0.216, 0.831] |
| A / single / baseline | 11/60 (18.3%) [10%, 28.3%] | -51.0156/60 (-0.85) [-1.12, -0.555] |
| A / single / oracle | 11/60 (18.3%) [10%, 28.3%] | -51.0156/60 (-0.85) [-1.12, -0.555] |
| A / single / proposed | 11/60 (18.3%) [10%, 28.3%] | -51.0156/60 (-0.85) [-1.12, -0.555] |
| B / dual / baseline | 9/30 (30%) [13.3%, 46.7%] | -36.2812/30 (-1.21) [-1.94, -0.432] |
| B / dual / oracle | 12/30 (40%) [23.3%, 56.7%] | 11.5938/30 (0.386) [-0.179, 0.994] |
| B / dual / proposed | 11/30 (36.7%) [20%, 53.3%] | 9.32813/30 (0.311) [-0.289, 0.969] |
| B / single / baseline | 9/30 (30%) [13.3%, 46.7%] | -17.5937/30 (-0.586) [-1.12, -0.0234] |
| B / single / oracle | 9/30 (30%) [13.3%, 46.7%] | -16.9531/30 (-0.565) [-1.09, -0.00915] |
| B / single / proposed | 9/30 (30%) [13.3%, 46.7%] | -17.5937/30 (-0.586) [-1.12, -0.0234] |

See metrics.json for paired contrasts and individual rows for log probabilities.

## Per-seed Results

| Class / seed | Single exact | Dual exact | Key given correct entry | Second hop given correct entry |
|---|---:|---:|---:|---:|
| A / 804271 | 20/20 (100%) | 19/20 (95%) | 19/19 (100%) | 19/19 (100%) |
| A / 804287 | 20/20 (100%) | 20/20 (100%) | 20/20 (100%) | 20/20 (100%) |
| A / 804313 | 20/20 (100%) | 20/20 (100%) | 20/20 (100%) | 20/20 (100%) |
| B / 804329 | 10/10 (100%) | 9/10 (90%) | 9/9 (100%) | 9/9 (100%) |
| B / 804337 | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| B / 804357 | 9/10 (90%) | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |

## Confidence Intervals

95% percentile intervals use 2,000 seed-stratified group resamples with bootstrap seed 804367. Single and dual queries are sampled together.

## Gate Results

- A single_exact — PASS
- A zero_single_over_expansion — PASS
- A dual_first_hop — PASS
- A conditional_key_accuracy — PASS
- A conditional_second_hop_recall — PASS
- A dual_exact — PASS
- A dual_over_expansion — PASS
- A same_first_hop_ranking — PASS
- A single_no_regression — PASS
- A dual_no_regression — PASS
- B single_exact — PASS
- B zero_single_over_expansion — PASS
- B dual_first_hop — PASS
- B conditional_key_accuracy — PASS
- B conditional_second_hop_recall — PASS
- B dual_exact — PASS
- B dual_over_expansion — PASS
- B same_first_hop_ranking — PASS
- B single_no_regression — PASS
- B dual_no_regression — PASS

## Limitations

The experiment covers five candidate Cells, explicit association keys, known relation templates and candidate QA.

## Final Decision

A PASS, B PASS. Record limited-scope independent evidence for exact typed association and report candidate QA separately.
