"""Native reset control without Cell operations."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.request import urlopen

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from native_parity import (BUDGET, CHUNK, CLOSURE, CUE, SDK_COMMIT, cache_boundary,
                           digest, fixture, prepare_review, read_json, write_json, write_rows)

FORMAT = "minicells.mce002.native-reset-control.v1"
PARITY_COMMIT = "dc7ee6ed8c09a999c001cf628557d7dffd2fa311"
PARITY_RUN = "minicells-mce002-native-parity-f09affcb4487"
PARITY_SOURCE = "615a3253d4f062576b94ad412bb83af37e0f20cd"
PARITY_CASES_SHA = "81f938ed675351a2bac93e4a5fb3f21bda7541c8e9b585a3dae057d4bd5bbac8"
PARITY_URL = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{PARITY_COMMIT}/artifacts/experiments/{PARITY_RUN}"
CELL_HASH_STATUS = "UNAVAILABLE_HISTORICAL_RECURRENT_HASH_NOT_CAPTURED"


def token_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def field_manifest(layers, field):
    def describe(node):
        if node is None:
            return None
        if isinstance(node, (tuple, list)):
            return {"kind": type(node).__name__, "items": [describe(value) for value in node]}
        if not torch.is_tensor(node):
            raise ValueError(f"Unexpected {field} value: {type(node).__name__}")
        raw = node.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
        return dict(dtype=str(node.dtype), shape=list(node.shape), stride=list(node.stride()),
                    sha256=hashlib.sha256(raw).hexdigest())

    values = [describe(layer[field]) for layer in layers]
    sha = hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(sha256=sha, layers=values)


def fresh_conv(layers):
    def empty(node):
        if isinstance(node, tuple):
            return tuple(empty(item) for item in node)
        if isinstance(node, list):
            return [empty(item) for item in node]
        if torch.is_tensor(node) or node is None:
            return None
        raise ValueError(f"Unexpected native convolution state value: {type(node).__name__}")

    # The pinned native kernels receive None for each bank on its first call.
    return [empty(layer["conv_state"]) for layer in layers]


def reset_cache(cache, *, layers_expected):
    layers = cache.to_legacy_cache()
    before = cache_boundary(cache)
    if (len(layers) != layers_expected or before["conv_layers"] != layers_expected
            or before["recurrent_layers"] != layers_expected or before["cursor"] <= 0):
        raise RuntimeError(f"Unexpected original native cache: {before}")
    metadata = {"before": before, "recurrent_before": field_manifest(layers, "recurrent_state"),
                "conv_before": field_manifest(layers, "conv_state")}
    conv = fresh_conv(layers)
    # Use the pinned native Cache constructor. It expects a list and preserves tensor objects.
    reset = type(cache).from_legacy_cache([dict(layer, conv_state=empty)
                                          for layer, empty in zip(layers, conv, strict=True)], seen_tokens=0)
    rebuilt = reset.to_legacy_cache()
    after = cache_boundary(reset)
    metadata.update(after=after, recurrent_after=field_manifest(rebuilt, "recurrent_state"),
                    conv_after=field_manifest(rebuilt, "conv_state"), layer_count=len(rebuilt))
    if (len(rebuilt) != layers_expected or after != dict(cursor=0, recurrent_layers=layers_expected, conv_layers=0)
            or [layer["conv_state"] for layer in rebuilt] != conv
            or metadata["recurrent_before"] != metadata["recurrent_after"]
            or cache_boundary(cache) != before):
        raise RuntimeError("Native reset changed recurrence, did not empty convolution, or affected the original cursor")
    return reset, metadata


def historical(out):
    root = out / "reference"
    root.mkdir()
    with urlopen(f"{PARITY_URL}/metadata.json", timeout=30) as stream:
        files = json.load(stream)
    if files["source_commit"] != PARITY_SOURCE or files["experiment_id"] != PARITY_RUN:
        raise RuntimeError("Unexpected parity publication identity")
    for name in ("decision.json", "case-records.jsonl", "worker-0/runtime.json", "worker-1/runtime.json"):
        receipt = next(record for record in files["files"] if record["path"] == name)
        with urlopen(f"{PARITY_URL}/{name}", timeout=30) as stream:
            raw = stream.read(receipt["bytes"] + 1)
        if len(raw) != receipt["bytes"] or hashlib.sha256(raw).hexdigest() != receipt["sha256"]:
            raise ValueError(f"Historical parity checksum mismatch: {name}")
        target = root / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(raw)
    validate_reference(out)


def validate_reference(out):
    rows, _ = fixture(out)
    root = out / "reference"
    decision = read_json(root / "decision.json")
    path = root / "case-records.jsonl"
    if (decision["source_commit"] != PARITY_SOURCE or decision["sdk_commit"] != SDK_COMMIT
            or decision["status"] != "MEASURED_PENDING_REVIEW"
            or decision["case_records_sha256"] != PARITY_CASES_SHA or digest(path) != PARITY_CASES_SHA):
        raise RuntimeError("Unrecognized historical parity records")
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    lanes = ("native_base", "native_full_context", "single_cell")
    by_case = {(r["case_id"], r["lane"]): r for r in records}
    if len(records) != 48 or set(by_case) != {(r["id"], lane) for r in rows for lane in lanes}:
        raise RuntimeError("Historical parity does not have 16 matched triples")
    for row in rows:
        prior = [by_case[row["id"], lane] for lane in lanes]
        if any(r["question"] != row["question"] or r["gold"] != row["gold"]
               or r["input_token_ids"] != prior[0]["input_token_ids"] or r["eos_token_id"] != 2 for r in prior):
            raise RuntimeError(f"Historical parity token or fixture identity differs: {row['id']}")
    return by_case


def step_native(backbone, cache, ids):
    return backbone.step(ids, [cache], [1.0])


def generate_reset(backbone, cache, query, cue, query_chunk):
    from minicells_native.generation import generate

    def step(ids):
        return step_native(backbone, cache, ids)

    for start in range(0, len(query), query_chunk):
        step(query[start:start + query_chunk])
    last = ((len(cue) - 1) // query_chunk) * query_chunk
    for start in range(0, last, query_chunk):
        step(cue[start:start + query_chunk])
    predicted = []

    def observe(_logits, token):
        predicted.append(token)

    text, answer = generate(backbone, cue[last:], step, BUDGET, 0, observe=observe, finite_check=True)
    ended = predicted[-1] == 2
    if predicted != answer + ([2] if ended else []) or (not ended and len(answer) != BUDGET):
        raise RuntimeError("Native termination is inconsistent")
    return dict(text=text, output_token_ids=predicted, generated_tokens=len(answer),
                finish_reason="eos" if ended else "length", eos_token_id=2)


@torch.inference_mode()
def worker(out, scratch, shard):
    from minicells_native.loader import load_backbone

    prior = validate_reference(out)
    rows, documents = fixture(out)
    reference = read_json(out / "reference" / f"worker-{shard}/runtime.json")
    env = read_json(CLOSURE / "environment-manifest.json")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "Tesla T4":
        raise RuntimeError("One visible T4 per worker is required")
    with torch.inference_mode(False):
        backbone = load_backbone(env["model_id"], "cuda", "fp16", public_sdk=True)
        backbone.enable_preview()
    sys.path.insert(0, str(CLOSURE))
    from gate_a import validate_environment
    from types import SimpleNamespace

    profile = validate_environment(SimpleNamespace(model_info=backbone.identity), env)
    if (profile != reference["profile"] or backbone.tokenizer.eos_token_id != 2
            or reference["temperature"] != 0 or reference["budget"] != BUDGET):
        raise RuntimeError("Runtime or generation configuration differs from historical parity")
    encode = lambda text: backbone.tokenizer.encode(text, add_special_tokens=False)
    prefix = encode(documents["single"])
    chunks = [prefix[i:i + CHUNK] for i in range(0, len(prefix), CHUNK)]
    if chunks != reference["write_chunks"] or reference["write_text_sha256"] != hashlib.sha256(documents["single"].encode()).hexdigest():
        raise RuntimeError("Historical native write tokens or text differ")
    path = out / f"worker-{shard}"
    path.mkdir()
    write_json(path / "runtime.json", {**reference, "profile": profile, "historical_cell": reference["cell"],
               "cell_recurrent_comparison": CELL_HASH_STATUS, "process_id": str(os.getpid()),
               "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"]})
    for case in rows[shard::2]:
        query, cue = encode(case["question"]), encode(CUE)
        full = prior[case["id"], "native_full_context"]
        if query + cue != full["input_token_ids"]:
            raise RuntimeError(f"Historical query token mismatch: {case['id']}")
        cache = backbone.stream({})
        for chunk in chunks:
            step_native(backbone, cache, chunk)
        if cache_boundary(cache) != full["query_boundary"]:
            raise RuntimeError(f"Historical native boundary differs: {case['id']}")
        reset, state = reset_cache(cache, layers_expected=24)
        del cache
        result = generate_reset(backbone, reset, query, cue, reference["query_chunk"])
        write_json(path / f"case-{case['id']}.json", dict(
            case_id=case["id"], lane="native_reset", question=case["question"], gold=case["gold"],
            aliases=case["aliases"], source_fact=case["original_text"], input_token_ids=query + cue,
            input_token_ids_sha256=token_hash(query + cue), state=state, weights_sha256=profile["weights_sha256"],
            tokenizer_sha256=profile["tokenizer_hash"], **result))
        print(f"NATIVE_RESET shard={shard} case={case['id']}", flush=True)


def collect(out):
    records = [read_json(p) for p in sorted(out.glob("worker-*/case-*.json"))]
    records.sort(key=lambda r: r["case_id"])
    states = {r["case_id"]: r.pop("state") for r in records}
    write_json(out / "state-manifest.json", dict(cases=states, cell_recurrent_comparison=CELL_HASH_STATUS))
    prepare_review(out, records)
    write_rows(out / "case-records.jsonl", records)
    finish = dict(Counter(r["finish_reason"] for r in records))
    if len(records) != 16:
        return False, len(records), finish
    expected = {row["id"] for row in fixture(out)[0]}
    return set(states) == expected, len(records), finish


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("shard", type=int, choices=(0, 1))
    args = parser.parse_args()
    worker(args.out, args.scratch, args.shard)
