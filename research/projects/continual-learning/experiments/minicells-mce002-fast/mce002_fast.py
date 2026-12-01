"""Execute the frozen MCE-002 FAST lanes through MiniCells' public SDK."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import sys
import time
from unittest.mock import patch
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
CLOSURE = HERE.parent / "minicells-sdk-integration-closure"
SDK_COMMIT = "1b21926440dfd616e518a6b169433ad17c8bca77"
FORMAT = "minicells.mce002.fast.v1"
FIXTURE_COMMIT = "a2d911d7dd5ff4b908bb0ef12c3e19d3db38ee37"
FIXTURE_PATH = "artifacts/experiments/minicells-mvp-evaluation-001/525ff08c7ba5"
FIXTURE_FILES = {
    "frozen-fixture.jsonl": (11018, "4566af1fa13203a18010b3719bb235e5a1bc767a479944cb0ddcbc1318a6000d"),
    "fast-manifest.json": (469, "0999b9b799edd2e3c183d82338e5e46c09a3047ae275f862db2580d8cceff718"),
}
BANKS = ("cell-a", "cell-b")
LANES = ("base", "text_oracle", "cell_oracle", "cell_oracle_2cell", "cell_auto_2cell")
RESTORED = "cell_restored"
BUDGET = 96
CHUNK = 32
GPU_COUNT = 2
EXPECTED = 88


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_bytes())


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def download_fixture(root):
    for name, (size, _) in FIXTURE_FILES.items():
        url = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{FIXTURE_COMMIT}/{FIXTURE_PATH}/{name}"
        with urlopen(url, timeout=30) as stream:
            (root / name).write_bytes(stream.read(size + 1))
    fixture(root)


def fixture(root):
    for name, (size, sha) in FIXTURE_FILES.items():
        path = root / name
        if path.stat().st_size != size or digest(path) != sha:
            raise ValueError(f"Frozen fixture integrity mismatch: {name}")
    manifest = read_json(root / "fast-manifest.json")
    rows = sorted(read_rows(root / "frozen-fixture.jsonl"), key=lambda row: row["fact_id"])
    if (len(rows) != 16 or len({r["id"] for r in rows}) != 16
            or {r["target_cell"] for r in rows} != set(BANKS)
            or not all(r["dual"] for r in rows) or sum(r["restore"] for r in rows) != 8):
        raise ValueError("Unexpected frozen FAST lane membership")
    documents = {"single": "\n\n".join(r["text"] for r in rows)}
    documents.update({bank: "\n\n".join(r["text"] for r in rows if r["target_cell"] == bank) for bank in BANKS})
    if {k: hashlib.sha256(v.encode()).hexdigest() for k, v in documents.items()} != manifest["document_sha256"]:
        raise ValueError("Historical write document reconstruction differs")
    return rows, documents


def expected_records(rows):
    return {(r["id"], lane) for r in rows for lane in
            (LANES + (RESTORED,) if r["restore"] else LANES)}


def identities(runtime):
    return {c.id: dict(name=c.name, revision=c.revision, state_hash=c.state_hash,
                       fingerprint=c.model_fingerprint, schema=c.state_schema_version,
                       tokens_written=c.tokens_written) for c in runtime.cells.list()}


def write_cell(runtime, name, document):
    cell = runtime.cells.create(name)
    runtime.cells.write(cell.id, document, chunk_size=CHUNK, resume=False)
    actual = identities(runtime)[cell.id]
    if (actual["schema"] != 2 or actual["revision"] != cell.revision + 1
            or not actual["tokens_written"] or not actual["state_hash"]):
        raise RuntimeError("Public write failed to commit a populated Full-State revision")
    return cell.id


def generate(runtime, case, lane, cells, expected, process_id):
    from minicells_native import query as query_module

    prompt = case["question"]
    if lane == "text_oracle":
        prompt = f"Memory:\n{case['original_text']}\n\n{prompt}"
    trace = []
    working_step = query_module.working_step

    def observe(mc, reader, selected, *args, **kwargs):
        step, caches = working_step(mc, reader, selected, *args, **kwargs)
        observed = dict(cells=list(selected), caches=len(caches),
                        separate_caches=len({id(cache) for cache in caches}) == len(caches), feeds=[])
        trace.append(observed)

        def infer(ids):
            observed["feeds"].append(list(ids))
            return step(ids)

        return infer, caches

    before = identities(runtime)
    with patch.object(query_module, "working_step", observe):
        result = runtime.query(prompt, cells=cells, update=False, max_new_tokens=BUDGET, temperature=0)
    after = identities(runtime)
    if before != after or result.update_committed or result.updated_cell_ids:
        raise RuntimeError("A read-only query modified persisted Cell metadata")
    expected = set(expected)
    executed = set(result.selected_cell_ids)
    if (len(trace) != 1 or trace[0]["cells"] != result.selected_cell_ids or not trace[0]["feeds"]
            or trace[0]["caches"] != max(1, len(executed)) or not trace[0]["separate_caches"]):
        raise RuntimeError("Query did not execute with independent caches for the reported Cell set")
    diag = result.diagnostics
    if (executed != expected or set(result.candidate_cell_ids) != expected
            or (cells == "auto" and (
                result.mode != "auto" or result.fallback_reason is not None
                or set(diag["ranked_cell_ids"]) != expected or set(result.cell_scores) != expected))
            or (len(expected) == 2 and diag["fusion_mode"] != "hierarchical_equal")):
        raise RuntimeError(f"Unexpected discovery, selection, or fusion for {lane}")
    output = list(diag["output_token_ids"])
    eos = runtime._backbone.tokenizer.eos_token_id
    finish = result.finish_reason
    if (not output or not 1 <= len(output) <= BUDGET or
            finish not in {"length", "eos"} or (eos in output[:-1]) or
            (finish == "eos") != (output[-1] == eos) or (finish == "length" and len(output) != BUDGET)):
        raise RuntimeError(f"Inconsistent generation termination for {lane}")
    steps = trace[0]["feeds"]
    prefill_count = len(steps) - len(output) + 1
    if prefill_count <= 0 or steps[prefill_count:] != [[token] for token in output[:-1]]:
        raise RuntimeError("Observed incremental decode does not match the generated token sequence")
    return dict(case_id=case["id"], lane=lane, process_id=process_id, target_cell=case["target_cell"],
                kind=case["kind"], question=case["question"], gold=case["gold"], aliases=case["aliases"],
                source_fact=case["original_text"], submitted_prompt=prompt,
                input_token_ids=[token for part in steps[:prefill_count] for token in part],
                output_token_ids=output, eos_token_id=eos, finish_reason=finish, text=result.text,
                executed=trace[0]["cells"], independent_work_caches=trace[0]["caches"],
                candidates=result.candidate_cell_ids, selected=result.selected_cell_ids,
                cell_scores=result.cell_scores, ranked_cell_ids=diag["ranked_cell_ids"],
                scoring_method=diag["scoring_method"], fusion_mode=diag["fusion_mode"],
                selection_top_k=diag["selection_top_k"], state=before, latency=result.latency,
                peak_gpu_bytes=diag["peak_gpu_bytes"])


def run_worker(out, scratch, shard, phase):
    from minicells import MiniCells
    import torch

    sys.path.insert(0, str(CLOSURE))
    from gate_a import validate_environment

    rows, docs = fixture(out)
    assigned = rows[shard::GPU_COUNT]
    frozen = read_json(CLOSURE / "environment-manifest.json")
    scratch.mkdir(parents=True, exist_ok=True)
    worker = out / f"worker-{shard}-{phase}"
    worker.mkdir()
    process_id = f"{os.getpid()}-{time.monotonic_ns()}"
    bundle = scratch / "single.zip"
    receipt = out / f"bundle-{shard}.json"
    if torch.cuda.device_count() != 1:
        raise RuntimeError("A shard must see exactly one GPU")
    with MiniCells.open(model=frozen["model_id"], storage=scratch / phase / "single",
                        dtype="fp16", max_cells=1) as single:
        actual = validate_environment(single, frozen)
        write_json(worker / "runtime.json", dict(profile=actual, gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                                                 process_id=process_id, shard=shard, phase=phase))
        if phase == "live":
            single_id = write_cell(single, "Single", docs["single"])
            single.cells.export_collection(bundle, cell_ids=[single_id])
            sha = digest(bundle)
            write_json(receipt, dict(sha256=sha, process_id=process_id, state=identities(single)))
            # Share the loaded immutable backbone across two isolated public SDK registries.
            with MiniCells._from_backbone(single._backbone, scratch / phase / "dual",
                                          public_sdk=True, max_cells=2, selection_top_k=2) as dual:
                ids = [write_cell(dual, bank, docs[bank]) for bank in BANKS]
                for case in assigned:
                    combos = ((single, [], []), (single, [], []), (single, [single_id], [single_id]),
                              (dual, ids, ids), (dual, "auto", ids))
                    for lane, (runtime, cells, expected) in zip(LANES, combos, strict=True):
                        row = generate(runtime, case, lane, cells, expected, process_id)
                        write_json(worker / f"{case['id']}.{lane}.json", row)
                    print(f"MCE002_LIVE shard={shard} case={case['id']}", flush=True)
        else:
            saved = read_json(receipt)
            if process_id == saved["process_id"] or digest(bundle) != saved["sha256"]:
                raise RuntimeError("Restore requires an independent process and the original collection archive")
            single.cells.import_collection(bundle)
            current = identities(single)
            if current != saved["state"] or len(current) != 1:
                raise RuntimeError("Restored Full-State identity, hash, or revision differs")
            ids = list(current)
            for case in assigned:
                if case["restore"]:
                    row = generate(single, case, RESTORED, ids, ids, process_id)
                    row.update(bundle_sha256=saved["sha256"], live_process_id=saved["process_id"])
                    write_json(worker / f"{case['id']}.{RESTORED}.json", row)
                    print(f"MCE002_RESTORED shard={shard} case={case['id']}", flush=True)
            if digest(bundle) != saved["sha256"]:
                raise RuntimeError("Restored queries changed the exported archive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("shard", type=int, choices=range(GPU_COUNT))
    parser.add_argument("phase", choices=("live", "restore"))
    args = parser.parse_args()
    run_worker(args.out, args.scratch, args.shard, args.phase)


if __name__ == "__main__":
    main()
