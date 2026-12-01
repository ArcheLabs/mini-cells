"""Run native and Single Cell free generation on the frozen MCE-002 FAST fixture."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "minicells-mce002-fast"))
from audit import prepare_review
from mce002_fast import (BUDGET, CHUNK, CLOSURE, SDK_COMMIT, digest, download_fixture, fixture,
                         generate, identities, read_json, write_cell, write_json, write_rows)

FORMAT = "minicells.mce002.native-parity.v1"
LANES = ("native_base", "native_full_context", "single_cell")
CUE = "\nAnswer:"
FAST_COMMIT = "2968b117575abfc0683d83c7d0b08f242aee9bbd"


def cache_boundary(cache):
    layers = cache.to_legacy_cache()

    def present(value):
        if isinstance(value, (list, tuple)):
            return any(present(item) for item in value)
        return value is not None

    return dict(cursor=cache.get_seq_length(),
                recurrent_layers=sum(present(layer.get("recurrent_state")) for layer in layers),
                conv_layers=sum(present(layer.get("conv_state")) for layer in layers))


def native(backbone, prompt, prefix, query_chunk):
    from minicells_native.generation import generate as generate_tokens
    import torch

    cache = backbone.stream({})
    eos = backbone.tokenizer.eos_token_id
    encode = lambda text: backbone.tokenizer.encode(text, add_special_tokens=False)
    user_ids, cue_ids = encode(prompt), encode(CUE)
    if not user_ids or not cue_ids or len(prefix) + len(user_ids) + len(cue_ids) + BUDGET > 2048:
        raise ValueError("Frozen prompt does not fit the native runtime")

    def step(ids):
        return backbone.step(ids, [cache], [1.0])

    predictions = []

    def observed(_logits, token):
        predictions.append(token)

    with torch.inference_mode():
        for start in range(0, len(prefix), CHUNK):
            step(prefix[start:start + CHUNK])
        boundary = cache_boundary(cache)
        if prefix and not all(boundary[key] > 0 for key in ("cursor", "conv_layers", "recurrent_layers")):
            raise RuntimeError(f"Continuous native context did not populate the expected state: {boundary}")
        for start in range(0, len(user_ids), query_chunk):
            step(user_ids[start:start + query_chunk])
        last = ((len(cue_ids) - 1) // query_chunk) * query_chunk
        for start in range(0, last, query_chunk):
            step(cue_ids[start:start + query_chunk])
        text, visible = generate_tokens(backbone, cue_ids[last:], step, BUDGET, 0,
                                        observe=observed, finite_check=True)
    ended = predictions[-1] == eos
    if predictions != visible + ([eos] if ended else []) or (not ended and len(visible) != BUDGET):
        raise RuntimeError("Native EOS or budget is inconsistent with returned tokens")
    return dict(text=text, input_token_ids=user_ids + cue_ids, output_token_ids=predictions,
                finish_reason="eos" if ended else "length", eos_token_id=eos, query_boundary=boundary)


def worker(out, scratch, shard):
    from minicells import MiniCells
    from minicells_native import query
    import torch

    sys.path.insert(0, str(CLOSURE))
    from gate_a import validate_environment

    cases, documents = fixture(out)
    frozen = read_json(CLOSURE / "environment-manifest.json")
    path = out / f"worker-{shard}"
    path.mkdir()
    process_id = str(os.getpid())
    with MiniCells.open(model=frozen["model_id"], storage=scratch, dtype="fp16", max_cells=1) as runtime:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Native parity worker requires one visible T4")
        profile = validate_environment(runtime, frozen)
        backbone = runtime._backbone
        written = []
        original = query.public_step

        def track_write(mc, reader, ids, caches, *args, **kwargs):
            written.append(list(ids))
            return original(mc, reader, ids, caches, *args, **kwargs)

        with patch.object(query, "public_step", track_write):
            cell = write_cell(runtime, "Single", documents["single"])
        prefix = backbone.tokenizer.encode(documents["single"], add_special_tokens=False)
        if written != [prefix[n:n + CHUNK] for n in range(0, len(prefix), CHUNK)]:
            raise RuntimeError("Public write and native context did not receive the same token chunks")
        initial = identities(runtime)[cell]
        write_json(path / "runtime.json", dict(profile=profile, process_id=process_id, gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                   write_chunks=written, write_text_sha256=hashlib.sha256(documents["single"].encode()).hexdigest(),
                   cell=initial, cell_read_boundary=dict(conv_restored=False, cursor_restored=False),
                   temperature=0, budget=BUDGET, query_chunk=runtime._write_chunk))

        for case in cases[shard::2]:
            prompt = case["question"]
            base = native(backbone, prompt, [], runtime._write_chunk)
            full = native(backbone, prompt, prefix, runtime._write_chunk)
            observed = []
            load_cache = query.new_query_cache

            def observe_cache(*args, **kwargs):
                cache = load_cache(*args, **kwargs)
                observed.append(cache_boundary(cache))
                return cache

            with patch.object(query, "new_query_cache", observe_cache):
                cell_result = generate(runtime, case, "single_cell", [cell], [cell], process_id)
            if (len(observed) != 1 or observed[0]["cursor"] != 0 or observed[0]["conv_layers"] != 0
                    or observed[0]["recurrent_layers"] == 0):
                raise RuntimeError(f"Public Cell query boundary changed: {observed}")
            cell_result["query_boundary"] = observed[0]
            if base["input_token_ids"] != full["input_token_ids"] or base["input_token_ids"] != cell_result["input_token_ids"]:
                raise RuntimeError(f"Query token mismatch: {case['id']}")
            common = dict(case_id=case["id"], question=prompt, submitted_prompt=prompt, gold=case["gold"],
                          aliases=case["aliases"], source_fact=case["original_text"], process_id=process_id)
            results = (dict(common, lane=LANES[0], **base), dict(common, lane=LANES[1], **full), cell_result)
            write_json(path / f"case-{case['id']}.json", results)
            print(f"NATIVE_PARITY shard={shard} case={case['id']}", flush=True)


def collect(out):
    from mce002_fast import FIXTURE_FILES

    records = [r for p in sorted(out.glob("worker-*/case-*.json")) for r in read_json(p)]
    records.sort(key=lambda row: (row["case_id"], row["lane"]))
    prepare_review(out, records)
    write_rows(out / "case-records.jsonl", records)
    expected = set()
    if all((out / name).is_file() and digest(out / name) == spec[1] for name, spec in FIXTURE_FILES.items()):
        cases, _ = fixture(out)
        expected = {(case["id"], lane) for case in cases for lane in LANES}
    complete = len(records) == 48 and {(r["case_id"],r["lane"]) for r in records} == expected
    metrics = {}
    for lane in LANES:
        selected = [r for r in records if r["lane"] == lane]
        metrics[lane] = dict(n=len(selected), finish=dict(Counter(r["finish_reason"] for r in selected)),
                             output_lengths=[len(r["output_token_ids"]) for r in selected])
    return complete, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("shard", type=int, choices=(0, 1))
    a = parser.parse_args()
    worker(a.out, a.scratch, a.shard)
