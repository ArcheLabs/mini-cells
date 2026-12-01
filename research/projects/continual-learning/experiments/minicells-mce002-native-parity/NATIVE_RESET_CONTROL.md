# MCE-002A Native Reset Control

Development diagnostic using the frozen MoM 1.3B, FP16 dual-T4 runtime, and 16
observed Native Baseline Parity questions. Generate 16 new texts in the
Native Reset arm only. Greedy decode with 96 new tokens, EOS 2 and the exact
historical question and answer-cue IDs. Reuse all three historical lanes.
The 15-minute target reserves time for publication. A timed-out run is incomplete.

For each question replay the historical 558 write tokens in their original
32-token chunks on a fresh native cache. Derive the empty convolution slots
from the native per-layer bank structure using the kernel's `None` initial
state, and reconstruct with the pinned native Cache API at `seen_tokens=0`.
Validate all 24 layers. Hash the tensor bytes, dtype, shape, and layout for
each recurrent and convolution slot before and after the intervention.
Record records, a separate state manifest, and a blind review queue.
No Cell is created, read, or imported by this arm.

The historical Single Cell worker receipt contains a composite state hash,
with no recurrent-only tensor manifest or saved tensor payload. Preserve the
historical receipt and mark a recurrent-only hash comparison unavailable.
The native pre/post byte comparison tests retention within the new arm.
Any differences between Native Reset and Single Cell can include different
write kernels or initial recurrent states. The design cannot localize such
a difference to the public query path alone. Conv State and Cursor are
reset jointly, so the two individual effects remain unidentified.

Compare historical Full Context versus Native Reset, Native Reset versus
historical Single Cell, and the original Full Context versus Single Cell.
Use the existing Codex review as a provisional historical annotation and
retain its status. Blind-review the 16 new outputs with the MCE-002A rubric.
Record per-case gains, losses and ties for correct, usable and EOS, plus
the direction of severe repetition and generation length. Report
`NO_ADDITIONAL_CELL_DEGRADATION_OBSERVED`, `RESET_EFFECT_OBSERVED`,
`CELL_PATH_DIFFERENCE_SUSPECTED`, or `INCONCLUSIVE` with case evidence and
the comparison limitations. An exact-equivalence claim exceeds this design.
The signed MCE-002A `QUALITY_FAIL` remains the release decision.

MOM-RECALL-V1 measured 6/6 candidate ranking advantages for continuous,
recurrent-only and fresh-process recurrent-only paths. MOM-MEMORY-BRIDGE-001
measured positive margins in 9/9 cases for 1.3B continuous, recurrent-only
and Full-State paths. These are candidate scoring results. [MOM-RECALL-V1](https://github.com/ArcheLabs/mini-cells/blob/222dda05ab48f7f5a5ddc52fa80b4872799f2dd4/artifacts/experiments/mom-recall-v1-1e90cccdbd78/RESULTS.md) · [MOM-MEMORY-BRIDGE-001](https://github.com/ArcheLabs/mini-cells/blob/222dda05ab48f7f5a5ddc52fa80b4872799f2dd4/artifacts/experiments/mom-memory-bridge-001/0b117b5493e8/report.md)

[Native Baseline Parity raw results](https://github.com/ArcheLabs/mini-cells/tree/dc7ee6ed8c09a999c001cf628557d7dffd2fa311/artifacts/experiments/minicells-mce002-native-parity-f09affcb4487) · [Prior AI-assisted review](https://github.com/ArcheLabs/mini-cells/tree/da5b2de5838726da163d978de37ae8f7afd68cd3/artifacts/experiments/minicells-mce002a-native-parity-f09affcb4487-codex-review-v1)

Run the standalone launcher as a Python script on the original Kaggle
notebook with GPU T4 x2, Internet and `GITHUB_TOKEN`. The launcher publishes
a branch and leaves a recovery ZIP in Saved Output. Set
`MCE002_RESET_RECOVERY` to an existing extracted run directory to publish
those results without new inference.
