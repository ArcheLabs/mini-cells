# SDK generation parity and 340M restoration results

The six diagnostic workers completed on Tesla T4 FP16 in 565.65 seconds.
The release status remains `BLOCKED_GENERATION_QUALITY`. This is development
evidence from two 14-token prompts and one 340M Cell restore.

## BASE results

Each matched SDK/native pair received identical token IDs in the same 9+5
prefill groups. Both used greedy decode, EOS ID 2 and a 48-token budget.

| Model | Prompt | First logit difference | Step 1 max absolute difference | First token difference |
| --- | --- | --- | --- | --- |
| 340M | Release QA | 1 | 0.0078125 | 6 |
| 340M | Completion with answer cue | 1 | 0.01171875 | All 48 equal |
| 1.3B | Release QA | 1 | 6.8359375 | 1 |
| 1.3B | Completion with answer cue | 1 | 3.69921875 | 3 |

At the first prediction, the earliest layer with a differing cache tensor
hash was layer 1 for both 340M cases and layer 0 for both 1.3B cases.
These are observation points. The experiment did not trace individual operators.
The 1.3B comparison includes the existing SDK T4 recurrent profile and fresh
process initialization. The 340M paths share the upstream execution profile
and also ran in separate processes.

For the native 9+5 versus contiguous 14-token prefill, logits differed on step 1
in all four cases. The first chosen token differed at steps 2 and 1 for 340M
and step 1 in both 1.3B cases. Segmentation is a first-class execution variable.
Native 340M output was fragmented in this fixture. Both prompts included the
answer cue. They do not establish raw continuation or general model quality.

## EOS and recovery

All 14 generated records, including the native prefill and restore controls,
reached the 48-token limit. None selected EOS ID 2. The recorded termination
reason agrees with the generated IDs.

The 340M restore matched the persisted tensors element by element, structure,
hash, revision and initial working-cache fingerprints. All 48 full logits
vectors and the generated IDs matched, as did cache hashes at the first
prediction and after the final forward. The earlier release-smoke discrepancy
was not reproduced with this new Cell. It remains evidence of a difference in
that earlier run and does not establish an intermittent serialization defect.

## Follow-up

To isolate the 1.3B profile and segmentation effects, compare upstream and
the existing corrected T4 profile on the same loaded model in the same process,
each with both split and contiguous prefill, with fresh independent caches.
Capture the first-layer packing, ShortConv output and recurrent kernel inputs.
For 340M start with same-process fresh-cache duplicates and a matched-history
fresh-process control. Keep a raw continuation quality check separate from
the matched answer-cue fixtures.

[Published decision, step-level traces and run metadata](https://github.com/ArcheLabs/mini-cells/tree/1aa3d480b3acc7e1bed1e6830b5ceae795f454df/artifacts/experiments/minicells-sdk-generation-parity-001-7165533e4fd8)
