# SDK generation parity and 340M restoration diagnostic

Status is development-only. The release decision remains
BLOCKED_GENERATION_QUALITY. The experiment uses the existing SDK source and
keeps its routing, state updates, fusion and generation behavior.

## BASE comparison

For each registered model, call the public SDK query with cells=[], update=False,
greedy decoding and a budget of 48. Capture the input token groups actually fed
to the model. In a fresh process, load the same immutable assets and call the
upstream inner model and language-model head with the returned native recurrent cache,
the same token groups and a separate greedy driver. The common loader validates
asset identity and provides the FLA ABI adapter. The native run omits the SDK
T4 recurrent profile. No claim about GenerationMixin defaults follows from
this controlled comparison. At the pinned revision the outer CausalLM wrapper
attempts to add the routing auxiliary loss to None when labels are absent.
The diagnostic bypasses only that wrapper and calls the same upstream head.

Run the release smoke question and a completion-style prompt. Both SDK prompts
retain the answer cue. A separate short-input native check compares split
prefill with one contiguous forward over exactly the same input IDs. It tests
segmentation without changing the prompt. EOS uses the tokenizer ID in both
primary lanes. Save model and generation-config EOS IDs too, since upstream
default stop settings may differ from the controlled setting.

Each result records the actual input groups and decode inputs, state cursor per
forward, the first and final cache digests, the greedy tokens, selected logits,
Top-1/Top-2 margins, EOS flags and decoded text. Logit error statistics are
computed on matching prefixes up to and including the first unequal selected
token. Full FP32 logits for each free-running lane stay in Kaggle Output.
The GitHub bundle contains their hashes and the per-step comparison.

## 340M restore

Export a v2 Cell from the same process that measures the pre-restore query.
Import in a new interpreter. Compare the full saved tensors element by element,
the structure, hash, revision and pre-query working cache, then compare
execution using the same logit and token diagnostics. This repeats the restore
check with a newly created Cell. The producer also executes writes, so any
residual divergence needs a separate process-history control before assigning
a kernel cause.

## Kaggle entry

Save and run [the script](../../apps/mom-native-cells/kaggle_sdk_generation_parity.py)
with T4, Internet and GITHUB_TOKEN. It selects one T4, records the exact source
commit and publishes development diagnostics. Interpret the two models and the
restore check independently. Deliberate execution-profile differences,
prefill segmentation and process initialization can all affect parity.


## Initial attempt

The first run completed the SDK BASE traces and published a BLOCKED diagnosis.
A temporary restore cache had a zero cursor with retained recurrent banks, so the
portable bundle validator rejected it as expected. The diagnostic now fingerprints
the temporary cache directly and leaves portable bundle validation intact.
The prior run yielded no completed paired comparison.
[Original run](https://github.com/ArcheLabs/mini-cells/tree/d587f4f83b3b8c0b4da99a4792db322d3bbd2e1a/artifacts/experiments/minicells-sdk-generation-parity-001-a73f4be7a0fa)
