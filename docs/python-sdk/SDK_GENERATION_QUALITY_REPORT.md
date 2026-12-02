# SDK Natural Language Generation — Gate C

**Status: READY_FOR_SEPARATE_QUALITY_GATE. Original 24-task scoring manifest unresolved.**

The historical records labelled as the SDK 24-output smoke are 12 per
checkpoint, including repeated queries, alternative lanes and state update
checks. The 1.3B subset cannot supply an independent denominator of 24 by
itself. MVP-QUALITY-001 is a separate frozen dataset. It is preserved for
provenance, with no substitution for this gate.

Before running, recover the intended tasks with their gold rubric, natural
language input, prompt, memory dependency and source identity. Preserve the
Native BASE, SDK BASE and SDK explicit/automatic lanes on matching IDs and
greedy budget 128. Freeze effective EOS and stop settings before observing
outputs. Archive every generated token/text plus human scores for correctness,
completeness, relevance and coherence. Targets remain 18/24 meaning-correct,
20/24 complete, at most 2/24 severely repetitive, zero empty/invalid, at least
18/24 EOS or valid stop, and at least 75% correct on marked memory-dependent
answers.

Historical smoke and two-prompt parity results remain development evidence.
They are insufficient for release sign-off.

MCE-001 FULL remains the pre-SDK reference for a separate, matched comparison
with the research Shared Norm path. The 18-question Gate B pass does not
establish parity with that benchmark or substitute for its original rubric.
