"""Standalone Kaggle Python Script for MCE-002 FAST (two Tesla T4s)."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from time import monotonic
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

REPO = "https://github.com/ArcheLabs/mini-cells.git"
BRANCH = "codex/mce002-fast"
EXPERIMENTS = "research/projects/continual-learning/experiments"
EXPERIMENT = f"{EXPERIMENTS}/minicells-mce002-fast"
CLOSURE = f"{EXPERIMENTS}/minicells-sdk-integration-closure"
PREFIX = "minicells-mce002-fast"
TOTAL_SECONDS = 3600
PUBLICATION_RESERVE = 120


def command(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def stdout(*args, **kwargs):
    return command(*args, capture_output=True, text=True, **kwargs).stdout.strip()


def remaining(deadline):
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise TimeoutError("MCE-002 FAST reached its deadline")
    return seconds


def checkout(source, ref):
    command("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
            "--branch", BRANCH, REPO, str(source), timeout=100)
    target = "HEAD"
    if ref != f"refs/heads/{BRANCH}" and stdout("git", "rev-parse", "HEAD", cwd=source, timeout=30) != ref:
        command("git", "fetch", "--depth=1", "--filter=blob:none", "origin", ref, cwd=source, timeout=100)
        target = "FETCH_HEAD"
    command("git", "sparse-checkout", "set", EXPERIMENT, CLOSURE, "apps/mom-native-cells", "src",
            "scripts/research", cwd=source, timeout=30)
    command("git", "checkout", "--detach", target, cwd=source, timeout=100)
    return stdout("git", "rev-parse", "HEAD", cwd=source, timeout=30)


def verify_sdk(source, sdk_commit):
    command("git", "fetch", "--depth=1", "--filter=blob:none", "origin", sdk_commit, cwd=source, timeout=90)
    for path in ("apps/mom-native-cells", "src", "pyproject.toml"):
        frozen = stdout("git", "rev-parse", f"{sdk_commit}:{path}", cwd=source, timeout=30)
        loaded = stdout("git", "rev-parse", f"HEAD:{path}", cwd=source, timeout=30)
        if frozen != loaded:
            raise RuntimeError(f"SDK differs from the frozen recovery candidate: {path}")


def devices():
    response = stdout("nvidia-smi", "--query-gpu=uuid,name,compute_cap", "--format=csv,noheader,nounits",
                      timeout=30)
    rows = [tuple(part.strip() for part in line.split(",")) for line in response.splitlines()]
    if (len(rows) != 2 or len({r[0] for r in rows}) != 2
            or any(r[1:] != ("Tesla T4", "7.5") for r in rows)):
        raise RuntimeError(f"Required two distinct Tesla T4 GPUs (7.5), observed {rows}")
    return [r[0] for r in rows]


def run_phase(source, out, scratch, uuids, phase, deadline, env):
    def worker(index, gpu):
        return subprocess.run(
            [sys.executable, "-I", str(source / EXPERIMENT / "mce002_fast.py"),
             str(out), str(scratch / f"worker-{index}"), str(index), phase],
            env={**env, "CUDA_VISIBLE_DEVICES": gpu}, timeout=remaining(deadline),
        ).returncode

    with ThreadPoolExecutor(max_workers=len(uuids)) as pool:
        tasks = [pool.submit(worker, i, gpu) for i, gpu in enumerate(uuids)]
        codes = [task.result() for task in tasks]
    if any(codes):
        raise RuntimeError(f"Phase {phase} worker exit codes {codes}")


def collect(out):
    from audit import prepare_review
    from mce002_fast import EXPECTED, digest, expected_records, fixture, read_json, write_rows

    rows = []
    for directory in sorted(out.glob("worker-*")):
        rows.extend(read_json(p) for p in sorted(directory.glob("mce001-fast-*.json")))
    rows.sort(key=lambda row: (row["case_id"], row["lane"]))
    prepare_review(out, rows)
    records = out / "case-records.jsonl"
    write_rows(records, rows)
    complete = False
    if (out / "fast-manifest.json").exists():
        cases, _ = fixture(out)
        keys = {(r["case_id"], r["lane"]) for r in rows}
        complete = len(rows) == EXPECTED and keys == expected_records(cases)
    inventory = dict(generations=dict(Counter(row["lane"] for row in rows)),
                     eos=dict(Counter(row["lane"] for row in rows if row["finish_reason"] == "eos")))
    return len(rows), complete, digest(records), inventory


def package(out):
    with ZipFile(out / "publication-recovery.zip", "w", ZIP_DEFLATED) as archive:
        for file in sorted(out.rglob("*")):
            if file.is_file() and file.suffix not in (".zip", ".tmp"):
                archive.write(file, file.relative_to(out))


def publish(source, out):
    sys.path.insert(0, str(source))
    from mce002_fast import FORMAT, read_json
    from scripts.research.publish_experiment_results import (
        ExperimentSpec, prepare_artifacts, push_results,
    )

    decision = read_json(out / "decision.json")
    run_id = out.name
    commit = stdout("git", "rev-parse", "HEAD", cwd=source, timeout=30)
    if (not re.fullmatch(PREFIX + r"-[0-9a-f]{12}", run_id)
            or decision["source_commit"] != commit or decision["format"] != FORMAT):
        raise ValueError("Publication source or run ID does not match the measurement")
    relative = f"results/{run_id}"
    artifact = f"artifacts/experiments/{run_id}"
    branch = f"kaggle/{run_id}"
    command("git", "sparse-checkout", "add", artifact, cwd=source, timeout=30)
    shutil.copytree(out, source / relative, ignore=shutil.ignore_patterns("*.zip", "*.tmp"))
    files = tuple(sorted(str(p.relative_to(out)) for p in out.rglob("*")
                  if p.is_file() and p.suffix not in (".zip", ".tmp")
                  and not (p.parent.name.startswith("worker-") and p.name.startswith("mce001-fast-"))))
    spec = ExperimentSpec(relative, artifact, files, branch, FORMAT)
    path = prepare_artifacts(source, run_id, spec, decision["script_version_id"])
    push_results(source, path, run_id, branch, "GITHUB_TOKEN", "origin/main")
    print(f"MCE002_PUBLISHED {branch} {decision['status']}", flush=True)


def main():
    started = monotonic()
    deadline = started + TOTAL_SECONDS
    worker_deadline = deadline - PUBLICATION_RESERVE
    recovered = os.getenv("MCE002_RECOVERED_RESULTS")
    with tempfile.TemporaryDirectory(prefix="mce002-fast-") as tmp:
        scratch = Path(tmp)
        source = scratch / "source"
        out = Path(recovered) if recovered else Path("/kaggle/working") / f"{PREFIX}-{uuid4().hex[:12]}"
        ref = (json.loads((out / "decision.json").read_bytes())["source_commit"] if recovered
               else os.getenv("MCE002_SOURCE_COMMIT") or f"refs/heads/{BRANCH}")
        commit = checkout(source, ref)
        if ref != f"refs/heads/{BRANCH}" and commit != ref:
            raise ValueError("Resolved source does not match the pinned commit")

        launcher = source / EXPERIMENT / "kaggle_mce002_fast.py"
        if not recovered:
            sys.path.insert(0, str(source / EXPERIMENT))
            sys.path.insert(0, str(source / CLOSURE))
            from kaggle_gate_a import install_runtime
            from mce002_fast import FORMAT, SDK_COMMIT, download_fixture, write_json

            out.mkdir(parents=True, exist_ok=False)
            error = None
            count, complete, record_sha, inventory = 0, False, None, {}
            try:
                sys.path.insert(0, str(source))
                from scripts.research.publish_experiment_results import load_github_token

                load_github_token("GITHUB_TOKEN")
                verify_sdk(source, SDK_COMMIT)
                download_fixture(out)
                gpu_ids = devices()
                env = install_runtime(source, scratch, commit)
                run_phase(source, out, scratch, gpu_ids, "live", worker_deadline, env)
                run_phase(source, out, scratch, gpu_ids, "restore", worker_deadline, env)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"MCE002_INCOMPLETE {error}", flush=True)
            try:
                count, complete, record_sha, inventory = collect(out)
            except (OSError, ValueError) as exc:
                error = error or f"{type(exc).__name__}: {exc}"
            passed_execution = complete and error is None
            status = "MEASURED_PENDING_HUMAN_REVIEW" if passed_execution else "INCOMPLETE"
            diagnosis = ("88 SDK outputs recorded and execution checks passed. Human review is required."
                         if passed_execution else error or "The frozen lane matrix is incomplete.")
            write_json(out / "decision.json", dict(
                format=FORMAT, status=status, diagnosis=diagnosis, source_commit=commit, sdk_commit=SDK_COMMIT,
                script_version_id=os.getenv("KAGGLE_SCRIPT_VERSION_ID"), generated=count, lane_inventory=inventory,
                case_records_sha256=record_sha, inference_elapsed_seconds=round(monotonic() - started, 3),
                execution="PASS" if passed_execution else "INCOMPLETE",
                human_audit="PENDING", cross_cell_reasoning="NOT_EVALUATED", routing_accuracy="NOT_EVALUATED",
            ))
            package(out)
        command(sys.executable, "-I", str(launcher), "--publish", str(source), str(out),
                timeout=remaining(deadline))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--publish":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        publish(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main()
