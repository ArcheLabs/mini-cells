"""Public SDK 0.1 smoke using real, registered MoM weights on a T4."""
import argparse
from dataclasses import asdict
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import torch

from minicells import MiniCells


MODELS = {"340m": "linear-moe-hub/MoM-Gated-Deltanet-340M",
          "1.3b": "linear-moe-hub/MoM-Gated-Deltanet-1.3B"}
QUESTION = "Where is the Atlas project review held?"
BUDGET = 48


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def query(mc, path, name, prompt, cells, *, update=False):
    reply = mc.query(prompt, cells=cells, update=update, max_new_tokens=BUDGET)
    assert reply.finish_reason in {"eos", "length"}
    assert 0 <= reply.generation_tokens <= BUDGET
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(case=name, prompt=prompt, budget=BUDGET,
                                     temperature=0, **asdict(reply)), allow_nan=False) + "\n")
    return reply


def author(args):
    output = args.output
    evidence = output / "generation.jsonl"
    with MiniCells.open(model=MODELS[args.model], dtype="fp16", storage=output / "author") as mc:
        write_json(output / "identity.json", dict(
            **mc.model_info, pid=os.getpid(), python=platform.python_version(),
            platform=platform.platform(), cuda=torch.version.cuda,
            driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                            "--format=csv,noheader"], text=True).splitlines()[0],
            gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
            dependencies={package: version(package) for package in
                          ("torch", "triton", "transformers", "flash-linear-attention",
                           "huggingface-hub", "tokenizers", "safetensors", "mini-cells")},
        ))
        a, b = [mc.cells.create(name) for name in ("Atlas", "Review")]
        a = mc.cells.write(a.id, "The Atlas team runs daily builds. Mira coordinates the team. "
                           "Their next review is scheduled for Redwood Hall.")
        b = mc.cells.write(b.id, "Redwood Hall is inside the Meridian Library. "
                           "Visitors enter the library through its east gate.")
        a, b = mc.cells.get(a.id), mc.cells.get(b.id)
        assert a.state_schema_version == b.state_schema_version == 2
        assert a.revision == b.revision == 1 and a.state_hash != b.state_hash
        for lane, cells in (("base", []), ("single_a", [a.id]), ("single_b", [b.id]),
                            ("explicit_dual", [a.id, b.id]), ("auto_dual", "auto")):
            reply = query(mc, evidence, lane, QUESTION, cells)
            expected = {a.id, b.id} if cells == "auto" else set(cells)
            assert set(reply.selected_cell_ids) == expected and not reply.update_committed
        repeated = query(mc, evidence, "read_only_repeat", QUESTION, [a.id])
        assert repeated.state_hashes_after[a.id] == a.state_hash and mc.cells.get(a.id) == a

        reply = query(mc, evidence, "stateful_input",
                      "The Atlas team moved its review to Glass Pavilion. Please acknowledge the change.",
                      [a.id], update=True)
        assert reply.update_committed and reply.updated_cell_ids == [a.id]
        a = mc.cells.get(a.id)
        assert a.revision == 2 and mc.cells.get(b.id) == b
        query(mc, evidence, "stateful_readback", QUESTION, [a.id])
        reply = query(mc, evidence, "dual_commit", "The next event is Tuesday. Please acknowledge.",
                      [a.id, b.id], update=True)
        assert set(reply.updated_cell_ids) == {a.id, b.id}
        assert reply.cell_revisions_after == {a.id: 3, b.id: 2}
        a = mc.cells.get(a.id)
        assert a.state_hash != mc.cells.get(b.id).state_hash
        query(mc, evidence, "before_export", QUESTION, [a.id])
        bundle = mc.cells.export(a.id, output / "portable.cell.zip")
        with bundle.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        write_json(output / "export.json", dict(cell=asdict(a), pid=os.getpid(), bundle_sha256=digest))
    write_json(output / "author-gates.json", dict(
        loaded=True, natural_text_write=True, user_input_update=True, multi_cell_update=True,
        explicit_and_automatic_selection=True, read_only_state_unchanged=True))


def restore(args):
    output = args.output
    receipt = json.loads((output / "export.json").read_text())
    assert os.getpid() != receipt["pid"]
    bundle = output / "portable.cell.zip"
    with bundle.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == receipt["bundle_sha256"]
    with MiniCells.open(model=MODELS[args.model], dtype="fp16", storage=output / "reader") as mc:
        cell = mc.cells.import_cell(bundle)
        assert asdict(cell) == receipt["cell"]
        query(mc, output / "generation.jsonl", "after_restore", QUESTION, [cell.id])
        assert mc.cells.get(cell.id) == cell
        update = query(mc, output / "generation.jsonl", "after_restore_update",
                       "The follow-up will take place on Thursday. Please acknowledge.", [cell.id], update=True)
        assert update.update_committed and update.cell_revisions_after[cell.id] == cell.revision + 1
        mc.cells.export(cell.id, output / "continued.cell.zip")
    write_json(output / "restore-gates.json", dict(cross_process_restore=True,
               continuation_after_restore=True, restored_pid=os.getpid()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=MODELS, default="1.3b")
    parser.add_argument("--worker", choices=("author", "restore"))
    args = parser.parse_args()
    if (torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "Tesla T4"
            or torch.cuda.get_device_capability(0) != (7, 5)):
        raise RuntimeError("Expose one Tesla T4 as CUDA device 0")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        (author if args.worker == "author" else restore)(args)
        return
    evidence = args.output / "generation.jsonl"
    if evidence.exists():
        raise FileExistsError("Use an empty output directory for each smoke")
    for worker in ("author", "restore"):
        print(f"SDK_01_SMOKE model={args.model} worker={worker}", flush=True)
        subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), str(args.output),
                        "--model", args.model, "--worker", worker], check=True, timeout=1800)
    write_json(args.output / "smoke-decision.json", dict(engineering_status="PASS",
               generation_review="PENDING", release_status="BLOCKED_PENDING_REVIEW",
               model=MODELS[args.model], generation_rows=len(evidence.read_text().splitlines())))


if __name__ == "__main__":
    main()
