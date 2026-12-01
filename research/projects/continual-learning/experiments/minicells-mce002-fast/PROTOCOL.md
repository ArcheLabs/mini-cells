# MCE-002 FAST — Native Cell SDK Integration Validation

**Frozen for execution. FAST fixture previously observed. Pending T4 execution and human review.**

This run tests the recovered Python SDK as a release candidate on a bounded,
previously observed fixture. Gate A integration and Gate B memory regression
retain their existing receipts. This protocol is the generation and integration
quality gate for the current MVP. A pass is eligible for SDK Release Candidate
review with the scope specified below.

## Frozen inputs and execution

- SDK code commit `1b21926440dfd616e518a6b169433ad17c8bca77`. The launcher compares the SDK tree and package configuration against this commit before installation.
- Original MCE-001 FAST fixture at `a2d911d7dd5ff4b908bb0ef12c3e19d3db38ee37`. The launcher verifies the two source files and reconstructed three write documents with SHA-256. All 16 questions and 8 restore memberships remain in their original form.
- MoM-Gated-Deltanet-1.3B, revision `5c8be94196cb1827e820077680ac2ee46ac949bc`. Use the frozen model, tokenizer, MoM, FLA, and runtime dependencies from Gate A. Use unmodified public SDK inference with FP16, greedy decoding, native EOS, and a 96-token cap. Cell writes use 32-token chunks.
- Two Tesla T4 GPUs. Each runs a disjoint shard of eight questions through all live lanes. Independent processes import the matching exported Full-State collection for the restore probes, on the corresponding GPU. Inference stops with time reserved for publication within the one-hour budget. Historical FAST duration is a planning estimate. Actual elapsed time is recorded.
- The current SDK controls the generation prompt and tokenization. TEXT-ORACLE submits `Memory:\n{original_text}\n\n{question}`. Record the token IDs actually fed to generation, output IDs, decoded text, and termination reason.

| Lane | Generations | Purpose |
| --- | ---: | --- |
| BASE | 16 | Public query with an empty Cell list |
| TEXT-ORACLE | 16 | Original fact supplied as prompt text, diagnostic only |
| CELL-ORACLE | 16 | One explicit Full-State Cell containing all 16 facts |
| CELL-RESTORED | 8 | Same question and same Full-State Cell after import in a fresh process |
| CELL-ORACLE-2CELL | 16 | Both split-bank Cells explicitly requested and jointly read |
| CELL-AUTO-2CELL | 16 | Both split-bank Cells discovered, scored and jointly read via public auto mode with Top-K 2 |

Each question depends on one fact from one Cell. The double-Cell lanes
exercise both split-bank states even though one suffices to answer a given
question. The historical FAST two-Cell lane labels included a single selected
state in generation. Current two-Cell results therefore use a different
execution condition. With two candidates and Top-K 2 the auto lane exercises
discovery, scoring, dispatch, and execution. Selector scores and order are
recorded as diagnostics.

## Acceptance

The execution check requires all 88 expected case/lane pairs. Every write must
produce a populated Full-State v2 revision. Each query must preserve the
persisted Cell identity and revision. Explicit and automatic joint generation
must run with two independent working caches through the public hierarchical
fusion path. Automatic selection must discover, score and forward both eligible
IDs. Restore must come from the matching archive with a matching SHA-256,
Cell identity, state hash and revision in a fresh process.

The 88 raw outputs remain immutable. The review queue shows question, reference
fact, expected answer, aliases and unedited output. It omits the lane. For every
record annotate `correct`, `complete`, `relevant`, `severe_repetition` and
`contradiction`, with a reason. Answer correctness requires a supported
answer to the actual question. A gold string in an unrelated statement or a
list of guesses is insufficient. Mark contradiction for a material factual
conflict with the supported answer or its reference facts. Mark severe
repetition when a loop or extensive repeated text makes the response unusable.
An otherwise clear answer may include a short continuation. A usable answer
passes the first three checks with neither quality flag.

| Gate | Frozen criterion |
| --- | --- |
| Native memory gain | CELL-ORACLE has more paired usable-answer wins than losses against BASE on the 16 questions |
| Joint read | Explicit two-Cell execution succeeds and produces at least one usable answer in each target-bank group |
| Auto execution and quality | Both candidates actually participate in all auto reads, with at most two fewer usable answers than explicit joint reads |
| Functional restore | All 8 imports and matched reads pass state checks, with at most one usable live answer becoming unusable after restore |
| Severe response issues | At most two affected outputs in each 16-question Cell lane and at most one in the 8-question restore lane |

EOS and TEXT-ORACLE are diagnostic. Report paired wins, losses and ties and the
manual outcome for each lane. The measurement decision remains
`MEASURED_PENDING_HUMAN_REVIEW` until signed annotations are complete. The
audit script writes a separate acceptance report and preserves the raw output.

## Publication scope after a pass

| Capability | Release claim |
| --- | --- |
| Native Cell Memory | Verified on the frozen FAST fixture |
| Natural Language Query | Verified on the frozen FAST fixture |
| State Persistence & Restore | Verified on the eight matched restore probes |
| Multi-Cell Joint Read | Execution verified |
| Automatic Addressing | Execution verified. Competitive selection quality remains unevaluated. |
| Cross-Cell Reasoning | Unevaluated. Reserved for MCE-003. |

MCE-003 is a future independent experiment. It will use a candidate pool larger
than Top-K and questions whose supporting facts are split across indispensable
Cells. Explicit and automatic reads will be compared separately.

## Run and archive

Copy the Kaggle launcher into the existing Kaggle notebook as a Python script
and save a cloud run with **GPU T4 x2**, internet enabled, and the existing
`GITHUB_TOKEN` secret. It resolves its source, validates all inputs, returns
the result to GitHub, and retains `publication-recovery.zip` in Saved Output.
If GitHub return fails, set `MCE002_RECOVERED_RESULTS` to the recovered
original run directory and execute the same launcher. This mode only publishes.

Complete the labels in `review-template.jsonl` against `review-queue.jsonl`
and run `python audit.py RUN_DIR REVIEW_JSONL NEW_AUDIT_DIR --reviewer "Name"`.
The audit directory contains `ACCEPTANCE.md`, the signed annotations and the
machine-readable decision for Release Candidate review.

Prior evidence is recorded in the [MCE-001 FAST report](https://github.com/ArcheLabs/mini-cells/blob/a2d911d7dd5ff4b908bb0ef12c3e19d3db38ee37/artifacts/experiments/minicells-mvp-evaluation-001/525ff08c7ba5/report.md)
and the [Gate B recovery decision](https://github.com/ArcheLabs/mini-cells/blob/614d9628f67ace1d496cb359b35972c61a7c178d/artifacts/experiments/minicells-sdk-multicell-recovery-2b46edc33ac3/decision.json).
