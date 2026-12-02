from types import SimpleNamespace

from test_public_sdk import opened  # noqa: F401
from sdk_generation_parity import compare, trace_native, trace_sdk


def test_sdk_native_token_capture_and_eos(opened):
    backbone = opened._backbone

    class NativeModel:
        config = generation_config = SimpleNamespace(eos_token_id=0)

        @staticmethod
        def lm_head(hidden):
            return -hidden

        def model(self, *, input_ids, past_key_values, **options):
            hidden = backbone.step(input_ids[0].tolist(), [past_key_values], None)
            return SimpleNamespace(last_hidden_state=hidden, past_key_values=past_key_values)

    # Calling the outer wrapper would reproduce the upstream unlabeled loss failure.
    backbone.model = NativeModel()
    backbone.tokenizer.all_special_ids = [0]
    sdk, left = trace_sdk(opened, "example", [])
    native, right = trace_native(backbone, sdk["prefill_groups"])
    outcome = compare(sdk, native, left, right)

    assert sdk["input_token_ids"] == native["input_token_ids"]
    assert sdk["output_token_ids"] == native["output_token_ids"] == [0]
    assert sdk["finish_reason"] == native["finish_reason"] == "eos"
    assert outcome["first_token_difference"] is None
    assert outcome["first_logits_difference"] is None
    assert outcome["first_prediction_state_exact"]

    right = right.clone()
    right[0, 0] -= 0.25
    assert compare(sdk, native, left, right)["first_logits_difference"] == 1
    assert compare(sdk, native, left, right)["first_token_difference"] is None
    native["output_token_ids"] = [1]
    assert compare(sdk, native, left, right)["first_token_difference"] == 1


def test_trace_accepts_transient_zero_cursor_with_retained_banks(opened):
    cell = opened.cells.create("prior")
    written = opened.cells.write(cell.id, "retained native memory")
    backbone = opened._backbone
    backbone.model.config = backbone.model.generation_config = SimpleNamespace(eos_token_id=0)
    backbone.tokenizer.all_special_ids = [0]
    record, _ = trace_sdk(opened, "read", [cell.id])
    assert record["initial_working_state"]["tensor_sha256"]
    assert opened.cells.get(cell.id).state_hash == written.state_hash
