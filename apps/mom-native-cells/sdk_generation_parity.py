"""Development diagnostic for the frozen SDK 0.1 BASE and 340M restore."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from minicells import MiniCells
from minicells_native import query
from minicells_native.full_state import metadata
from minicells_native.loader import load_backbone
from minicells_native.model_registry import MODEL, MODEL_13B

MODELS = {"340m": MODEL, "1.3b": MODEL_13B}
BUDGET = 48
PROMPTS = {
    "release_qa": "Where is the Atlas project review held?",
    "completion_style_with_cue": "The labels on the laboratory shelves were organized by",
}
IDENTITY_FIELDS = ("model_id", "model_revision", "weights_sha256", "config_hash",
                   "tokenizer_id", "tokenizer_revision", "tokenizer_hash", "mom_revision", "dtype")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def eos_config(backbone):
    return dict(effective=backbone.tokenizer.eos_token_id,
                tokenizer=backbone.tokenizer.eos_token_id,
                model=backbone.model.config.eos_token_id,
                upstream_generation=backbone.model.generation_config.eos_token_id,
                other_special_ids=backbone.tokenizer.all_special_ids)


def tensor_digest(tensor):
    return sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def state_digest(cache):
    # A fresh query can resume recurrent banks with a zero cursor and absent
    # convolution history. This is a working cache, not a portable Cell bundle.
    tensor_hashes = {}

    def describe(value, path):
        if torch.is_tensor(value):
            digest = tensor_digest(value.detach().cpu())
            tensor_hashes[path] = digest
            return dict(shape=list(value.shape), stride=list(value.stride()), dtype=str(value.dtype))
        if isinstance(value, (list, tuple)):
            return dict(kind=type(value).__name__,
                        items=[describe(item, f"{path}.{i}") for i, item in enumerate(value)])
        if value is None:
            return None
        raise TypeError(f"Unexpected cache value at {path}: {type(value).__name__}")

    layers = [{key: describe(layer[key], f"{i}.{key}") for key in sorted(layer)}
              for i, layer in enumerate(cache.to_legacy_cache())]
    identity = json.dumps(dict(metadata(cache), layers=layers), sort_keys=True).encode()
    return dict(structure_sha256=sha256(identity).hexdigest(), tensor_sha256=tensor_hashes)


class Trace:
    def __init__(self):
        self.calls, self.logits, self.tokens, self.cursors = [], [], [], []

    def observe(self, logits, token):
        self.logits.append(logits.detach().float().cpu().flatten())
        self.tokens.append(token)

    def summary(self, text, eos):
        steps = []
        for token, logits in zip(self.tokens, self.logits, strict=True):
            values, ids = logits.topk(2)
            steps.append(dict(selected=token, eos=token == eos, selected_logit=float(logits[token]),
                              top_ids=ids.tolist(), top_logits=values.tolist(),
                              margin=float(values[0] - values[1]), logits_sha256=tensor_digest(logits)))
        return dict(text=text, output_token_ids=self.tokens, steps=steps, feed_ids=self.calls,
                    cursor_after_forward=self.cursors,
                    finish_reason="eos" if self.tokens[-1] == eos else "length")


def trace_sdk(mc, prompt, cells):
    trace = Trace()
    initial = first_state = cache = None
    working_step, generate = query.working_step, query.generate

    def instrument_working(*args, **kwargs):
        nonlocal initial, cache
        step, caches = working_step(*args, **kwargs)
        cache = caches[0]
        if cells:
            initial = state_digest(cache)

        def forward(ids):
            trace.calls.append(list(ids))
            hidden = step(ids)
            trace.cursors.append(int(caches[0].get_seq_length()))
            return hidden

        return forward, caches

    def instrument_generate(*args, observe=None, **kwargs):
        def observe_both(logits, token):
            nonlocal first_state
            trace.observe(logits, token)
            if len(trace.tokens) == 1:
                first_state = state_digest(cache)
            if observe:
                observe(logits, token)
        return generate(*args, observe=observe_both, **kwargs)

    with patch.object(query, "working_step", instrument_working), patch.object(query, "generate", instrument_generate):
        reply = mc.query(prompt, cells=cells, update=False, max_new_tokens=BUDGET, temperature=0)
    eos = mc._backbone.tokenizer.eos_token_id
    record = trace.summary(reply.text, eos)
    if (record["finish_reason"] != reply.finish_reason
            or trace.tokens != reply.diagnostics["output_token_ids"]):
        raise AssertionError("SDK EOS or output token telemetry differs from live generation")
    prefill_count = len(trace.calls) - len(trace.tokens) + 1
    record.update(prefill_groups=trace.calls[:prefill_count], input_token_ids=sum(trace.calls[:prefill_count], []),
                  initial_working_state=initial, eos_config=eos_config(mc._backbone),
                  first_prediction_state=first_state, final_forward_state=state_digest(cache))
    return record, torch.stack(trace.logits)


@torch.inference_mode()
def trace_native(backbone, prefill):
    # The pinned CausalLM wrapper adds aux_loss to None for an unlabeled forward.
    # Use its upstream model and lm_head directly, outside the SDK recurrent profile.
    trace = Trace()
    cache = backbone.cache_type()
    eos = backbone.tokenizer.eos_token_id

    def forward(ids):
        nonlocal cache
        trace.calls.append(list(ids))
        output = backbone.model.model(input_ids=torch.tensor([ids], device=backbone.device),
                                      past_key_values=cache, use_cache=True, return_dict=True)
        cache = output.past_key_values
        trace.cursors.append(int(cache.get_seq_length()))
        return backbone.model.lm_head(output.last_hidden_state[:, -1]).float()

    for ids in prefill[:-1]:
        forward(ids)
    ids = prefill[-1]
    first_state = None
    for _ in range(BUDGET):
        logits = forward(ids)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Nonfinite native logits")
        token = int(logits.argmax())
        trace.observe(logits, token)
        if len(trace.tokens) == 1:
            first_state = state_digest(cache)
        if token == eos:
            break
        ids = [token]
    output_ids = trace.tokens[:-1] if trace.tokens[-1] == eos else trace.tokens
    record = trace.summary(backbone.tokenizer.decode(output_ids, skip_special_tokens=True), eos)
    record.update(prefill_groups=prefill, input_token_ids=sum(prefill, []), eos_config=eos_config(backbone),
                  first_prediction_state=first_state, final_forward_state=state_digest(cache))
    return record, torch.stack(trace.logits)


def compare(left, right, a, b):
    if left["input_token_ids"] != right["input_token_ids"]:
        raise ValueError("Parity requires identical input IDs")
    if left["eos_config"]["effective"] != right["eos_config"]["effective"]:
        raise ValueError("Parity requires identical effective EOS")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Logits vocabulary differs")
    if len(a) != len(left["output_token_ids"]) or len(b) != len(right["output_token_ids"]):
        raise ValueError("Missing generation logits")
    prefill_a, prefill_b = len(left["prefill_groups"]), len(right["prefill_groups"])
    output = dict(first_logits_difference=None, first_token_difference=None, matched_prefix_steps=[],
                  same_finish_reason=left["finish_reason"] == right["finish_reason"],
                  same_text=left["text"] == right["text"],
                  first_prediction_state_exact=left["first_prediction_state"] == right["first_prediction_state"],
                  final_state_exact=left["final_forward_state"] == right["final_forward_state"])
    for i, (x, y) in enumerate(zip(a, b)):
        step = i + 1
        delta = (x - y).abs()
        exact = torch.equal(x, y)
        left_token, right_token = left["output_token_ids"][i], right["output_token_ids"][i]
        output["matched_prefix_steps"].append(dict(
            step=step, exact_logits=exact, max_abs=float(delta.max()), mean_abs=float(delta.mean()),
            left_cursor=left["cursor_after_forward"][prefill_a - 1 + i],
            right_cursor=right["cursor_after_forward"][prefill_b - 1 + i]))
        if not exact and output["first_logits_difference"] is None:
            output["first_logits_difference"] = step
        if left_token != right_token:
            output["first_token_difference"] = step
            break
    if output["first_token_difference"] is None and len(a) != len(b):
        output["first_token_difference"] = min(len(a), len(b)) + 1
    return output


def stage_record(output, key, record, logits):
    write_json(output / f"{key}.json", record)
    save_file({"logits": logits.contiguous()}, str(output / f"{key}.safetensors"))


def read_record(output, key):
    record = json.loads((output / f"{key}.json").read_text())
    logits = load_file(output / f"{key}.safetensors")["logits"]
    return record, logits


def sdk_worker(kind, output, scratch):
    with MiniCells.open(model=MODELS[kind], storage=scratch / f"{kind}-author", dtype="fp16") as mc:
        write_json(output / f"{kind}-sdk-identity.json", mc.model_info)
        for key, prompt in PROMPTS.items():
            stage_record(output, f"{kind}-{key}-sdk", *trace_sdk(mc, prompt, []))


def prepare_restore(output, scratch):
    with MiniCells.open(model=MODEL, storage=scratch / "340m-restore-author", dtype="fp16") as mc:
        cell = mc.cells.create("Atlas")
        mc.cells.write(cell.id, "The Atlas team runs daily builds and its review is at Redwood Hall.")
        mc.query("The Atlas team moved its review to Glass Pavilion. Please acknowledge the change.",
                 cells=[cell.id], max_new_tokens=BUDGET, temperature=0)
        cell = mc.cells.get(cell.id)
        state = mc.cells._state(cell.id)
        save_file(state.tensors, str(scratch / "pre-export-state.safetensors"))
        (scratch / "pre-export-structure.json").write_bytes(state.structure_bytes())
        record, logits = trace_sdk(mc, PROMPTS["release_qa"], [cell.id])
        assert mc.cells.get(cell.id) == cell
        record.update(state_hash=cell.state_hash, revision=cell.revision)
        mc.cells.export(cell.id, scratch / "restore.cell.zip")
        stage_record(output, "340m-live-restore", record, logits)

def native_worker(kind, output):
    backbone = load_backbone(MODELS[kind], "cuda", "fp16", public_sdk=True)
    sdk_identity = json.loads((output / f"{kind}-sdk-identity.json").read_text())
    if any(backbone.identity[key] != sdk_identity[key] for key in IDENTITY_FIELDS):
        raise ValueError("Native and SDK asset identities differ")
    write_json(output / f"{kind}-native-identity.json", backbone.identity)
    for key in PROMPTS:
        reference, a = read_record(output, f"{kind}-{key}-sdk")
        native, b = trace_native(backbone, reference["prefill_groups"])
        stage_record(output, f"{kind}-{key}-native", native, b)
        result = compare(reference, native, a, b)
        write_json(output / f"{kind}-{key}-comparison.json", result)
        if len(reference["input_token_ids"]) <= 64:
            contiguous, c = trace_native(backbone, [reference["input_token_ids"]])
            stage_record(output, f"{kind}-{key}-native-contiguous", contiguous, c)
            write_json(output / f"{kind}-{key}-prefill-comparison.json",
                       compare(native, contiguous, b, c))


def restore_worker(output, scratch):
    reference, a = read_record(output, "340m-live-restore")
    with MiniCells.open(model=MODEL, storage=scratch / "340m-reader", dtype="fp16") as mc:
        cell = mc.cells.import_cell(scratch / "restore.cell.zip")
        state = mc.cells._state(cell.id)
        original = load_file(scratch / "pre-export-state.safetensors")
        persisted_exact = (state.tensors.keys() == original.keys()
                           and all(t.dtype == original[k].dtype and torch.equal(t, original[k])
                                   for k, t in state.tensors.items()))
        structure_exact = state.structure_bytes() == (scratch / "pre-export-structure.json").read_bytes()
        record, b = trace_sdk(mc, PROMPTS["release_qa"], [cell.id])
        record.update(state_hash=cell.state_hash, revision=cell.revision)
        assert mc.cells.get(cell.id) == cell
    stage_record(output, "340m-fresh-restore", record, b)
    result = compare(reference, record, a, b)
    result.update(persisted_tensors_exact=persisted_exact, persisted_structure_exact=structure_exact,
                  state_hash_exact=reference["state_hash"] == record["state_hash"],
                  revision_exact=reference["revision"] == record["revision"],
                  working_cache_exact=reference["initial_working_state"] == record["initial_working_state"])
    write_json(output / "340m-restore-comparison.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--worker", choices=("sdk", "native", "prepare-restore", "restore"))
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    if (torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "Tesla T4"
            or torch.cuda.get_device_capability(0) != (7, 5)):
        raise RuntimeError("Expose one Tesla T4 as CUDA device 0")
    if args.worker == "sdk":
        sdk_worker(args.model, args.output, args.scratch)
    elif args.worker == "native":
        native_worker(args.model, args.output)
    elif args.worker == "prepare-restore":
        prepare_restore(args.output, args.scratch)
    elif args.worker == "restore":
        restore_worker(args.output, args.scratch)
    else:
        from importlib.metadata import version
        import platform

        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "environment.json", dict(
            python=platform.python_version(), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
            dependencies={package: version(package) for package in
                          ("torch", "triton", "transformers", "flash-linear-attention",
                           "huggingface-hub", "tokenizers", "safetensors", "mini-cells")}))
        workers = {}
        for kind, lanes in (("340m", ("sdk", "native")), ("1.3b", ("sdk", "native")),
                            ("340m", ("prepare-restore", "restore"))):
            for worker in lanes:
                print(f"SDK_GENERATION_PARITY model={kind} worker={worker}", flush=True)
                process = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()),
                                str(args.output), str(args.scratch), "--worker", worker, "--model", kind],
                               timeout=1800)
                workers[f"{kind}-{worker}"] = process.returncode
                write_json(args.output / "worker-status.json", workers)
                if worker in {"sdk", "prepare-restore"} and process.returncode:
                    break
        write_json(args.output / "summary.json", {
            path.stem: json.loads(path.read_text())
            for path in sorted(args.output.glob("*comparison.json"))
        })
        if len(workers) != 6 or any(workers.values()):
            raise RuntimeError("At least one diagnostic worker failed. See worker-status.json.")


if __name__ == "__main__":
    main()
