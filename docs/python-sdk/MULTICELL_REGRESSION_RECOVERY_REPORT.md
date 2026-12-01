# Gate B-MC recovery report

Status: MEMORY_REGRESSION_PASS. The final public SDK recheck passed on T4.

Memory Bridge and 1.3B Full-State Restore retain their verified passes.
The frozen Multi-Cell acceptance floors remain 0.7222 Recall@1, 0.8611
Recall@2, 0.8333 Complete Coverage@2, 8/9 explicit single-Cell positive
margins, 1/6 cross-Cell and 3/3 distractor. The executable uses the
full-precision values in the original result archive.

A valid run supplies the rank, prompt, schedule and interaction evidence
needed for Phase F. No production change is authorized before attribution.
A historical replay failure blocks attribution. A proposed scorer calibration
must use independent development data. The archived 18 cases remain
regression-only. After evidence supports a targeted fix, rerun the Multi-Cell
gate alone and carry forward the immutable Bridge and Restore receipts.
Gate C follows the completed Multi-Cell recheck.


## Recovery candidate

On the existing 1.3B T4 profile, default automatic ranking uses Routed
Relative Residual with the historical internal question prefix. Candidate
scoring also uses that historical prefix, while retaining segmented execution
and independent candidate caches. The public API still accepts natural
language. Free generation retains its previous input and input-state commit
semantics. This recovery targets ranking and candidate scoring, leaving
natural-language generation quality to Gate C.

Existing Shared Norm threshold inputs, if configured, still evaluate Shared
Norm on the original public input for rejection or eligibility. They are not
interpreted as residual scores. The default Top-2 regression lane has no
threshold fitted on the replay cases.

The [final recheck launcher](../../research/projects/continual-learning/experiments/minicells-sdk-integration-closure/kaggle_multicell_recovery.py)
writes the original 18 cases through the production SDK, evaluates the
same floors, records the actual token schedule from the scoring path and
links the frozen Bridge and Restore passes. The recorded run met every floor.

## Final result

The 18-question T4 replay restored all historical thresholds. The test verifies
the Repair benchmark and leaves MCE-001 FULL parity and natural-language
generation quality pending.

[Final T4 results](https://github.com/ArcheLabs/mini-cells/tree/614d9628f67ace1d496cb359b35972c61a7c178d/artifacts/experiments/minicells-sdk-multicell-recovery-2b46edc33ac3)
