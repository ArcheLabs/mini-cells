"""Run and publish MCE001 on two independent Kaggle T4 workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from importlib.metadata import version
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from kaggle_natural_answer_generalization import (
    APP, ROOT, checked_source, digest, git_output, run, run_and_log, verified_publication, write,
)

MCE = "research/projects/continual-learning/experiments/minicells-mvp-evaluation"
NAME = "minicells-mvp-evaluation-001"
FORMAT = "minicells.mce001.v1"


def gpu_ids():
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,compute_cap",
                                      "--format=csv,noheader,nounits"], text=True, timeout=20)
    devices = [uuid for line in output.splitlines() for uuid, name, cap in
               [tuple(v.strip() for v in line.split(","))] if name == "Tesla T4" and cap == "7.5"]
    if len(devices) != 2 or len(set(devices)) != 2:
        raise RuntimeError("Select GPU T4 x2 on Kaggle")
    return devices


def restore_checkpoint(path, saved, binding):
    path.mkdir()
    if saved is not None:
        if json.loads((saved / "binding.json").read_bytes()) != binding:
            raise ValueError("Saved checkpoint used another frozen protocol, dataset or mode")
        pattern = re.compile(r"(?:mce001-[a-z0-9_-]+-[ab][.]json|(?:single|dual)-[01][.](?:zip|json)|timing-[a-z0-9_-]+[.]json)")
        for item in saved.iterdir():
            if item.is_file() and pattern.fullmatch(item.name):
                shutil.copy2(item, path / item.name)
    write(path / "binding.json", binding)


def phase(out, repo, source, work, identity, mode, part, stage, devices, deadline):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(source), str(repo / ROOT)))}

    def task(index):
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("MCE001 execution budget exhausted")
        args = [sys.executable, "-u", str(source / "mce001.py"), str(out), "--repo", str(repo),
                "--work", str(work), "--identity", str(identity), "--mode", mode,
                "--worker", str(index), "--phase", stage, "--part", part]
        run_and_log(args, out / f"{part}-{stage}-{index}.log", cwd=repo,
                    env={**env, "CUDA_VISIBLE_DEVICES": devices[index]}, timeout=timeout)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(task, range(2)))


def forecast(checkpoint, mode, deadline):
    from mce001 import assignments, case_path, expected_lanes, pilot_ids, read
    from mce001_dataset import load
    from statistics import mean

    rows, _, _ = load(mode)
    pilot = pilot_ids(rows)
    timings = {}
    for case in rows:
        if case["id"] in pilot:
            for stage in ("a", "b"):
                for lane, obs in read(case_path(checkpoint, case["id"], stage))["lanes"].items():
                    timings.setdefault(lane, []).append(obs)
    seconds = {lane: mean(obs["execution_seconds"] for obs in values) for lane, values in timings.items()}
    scored = {lane: mean(obs["candidate_scoring_seconds"] for obs in values) for lane, values in timings.items()}
    projected = []
    for part in assignments(rows):
        tasks = [(r, phase_) for r in part for phase_ in ("a", "b") if phase_ == "a" or r["restore"]]
        remaining = [(case, phase_) for case, phase_ in tasks if not case_path(checkpoint, case["id"], phase_).exists()]
        projected.append(sum(seconds[lane] for r, phase_ in remaining for lane in expected_lanes(r, phase_)))
    # Account for the next fresh model loads and state imports on both workers.
    setup = [read(p) for p in sorted(checkpoint.glob("timing-*-pilot-*.json"))]
    overhead = sum(max((d["model_load_seconds"] + sum(d["single"].values()) +
                        sum(d["dual"].values()) for d in setup if d["phase"] == stage), default=90)
                   for stage in ("a", "b"))
    estimate = max(projected) * 1.15 + overhead + 60
    return dict(pilot_case_ids=sorted(pilot), mean_total_seconds=seconds,
                mean_candidate_scoring_seconds=scored, worker_setup=setup,
                projected_worker_inference_seconds=projected,
                projected_remaining_seconds=estimate, remaining_budget_seconds=deadline - time.monotonic())


def publish(repo, out, label, identity):
    from scripts.research.publish_experiment_results import ExperimentSpec, prepare_artifacts, push_results

    started = time.monotonic()

    names = sorted(f.name for f in out.iterdir() if f.is_file() and f.suffix in {".json", ".jsonl", ".md", ".log"}
                   and f.name not in ("manifest.json", "publication_receipt.json"))
    hashes = {name: digest(out / name) for name in names}
    branch = f"kaggle/{label}"
    artifact = f"artifacts/experiments/{NAME}/{identity['run_id']}"
    relative = f"results/{label}"
    manifest = out / "manifest.json"
    write(manifest, dict(identity, artifacts_sha256=hashes, publication_branch=branch))
    names.append("manifest.json")
    with ZipFile(out / "publication-recovery.zip", "w", compression=ZIP_DEFLATED) as zipfile:
        for name in names:
            zipfile.write(out / name, name)
    staged = repo / relative
    staged.mkdir(parents=True)
    for name in names:
        shutil.copy2(out / name, staged / name)
    run("git", "sparse-checkout", "add", artifact, cwd=repo, timeout=120)
    bundle = prepare_artifacts(repo, label, ExperimentSpec(relative, artifact, tuple(names), branch, FORMAT),
                               identity["script_version_id"])
    push_results(repo, bundle, label, branch, "GITHUB_TOKEN", "origin/main")
    commit = git_output(repo, "rev-parse", "HEAD").strip()
    verified_publication(repo, branch, commit, artifact, hashes, digest(manifest))
    write(out / "publication_receipt.json", dict(branch=branch, commit=commit, archive_seconds=time.monotonic() - started))
    print(f"MCE001_PUBLISHED {branch} {commit}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--mode", choices=("fast", "full"), required=True)
    parser.add_argument("--resume-dir", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.source_commit):
        parser.error("Expected a full immutable Git SHA")
    started = time.monotonic()
    run_id = uuid4().hex[:12]
    label = f"{NAME}-{args.mode}-{run_id}"
    out = Path("/kaggle/working") / label
    out.mkdir()
    identity = dict(source_commit=args.source_commit, mode=args.mode, run_id=run_id,
                    session_id=run_id, script_version_id=os.getenv("KAGGLE_SCRIPT_VERSION_ID") or None)
    decision = dict(format=FORMAT, experiment=NAME, engineering_status="BLOCKED",
                    scientific_status="NOT_EVALUATED", status="INCOMPLETE")
    with TemporaryDirectory(prefix="mce001-") as tmp:
        temp = Path(tmp)
        repo = temp / "source"
        identity["git_tree"] = checked_source(repo, args.source_commit)
        run("git", "sparse-checkout", "add", MCE, cwd=repo, timeout=180)
        source = repo / MCE
        targets = {Path(__file__).name: source, "kaggle_natural_answer_generalization.py": repo / ROOT}
        for name, folder in targets.items():
            if digest(Path(__file__).with_name(name)) != digest(folder / name):
                raise RuntimeError("Launcher differs from pinned Git source")
        sys.path[:0] = [str(source), str(repo / ROOT), str(repo)]
        from scripts.research.publish_experiment_results import load_github_token

        load_github_token("GITHUB_TOKEN")
        error = None
        render = None
        try:
            devices = gpu_ids()
            constraints = temp / "constraints.txt"
            constraints.write_text(f"torch=={version('torch')}\ntriton=={version('triton')}\n")
            run_and_log([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                         str(repo / APP), "--wheel-dir", str(temp)], out / "wheel.log",
                        cwd=temp, env=os.environ.copy(), timeout=180)
            wheel, = temp.glob("minicells_native_sdk-0.1.0-*.whl")
            run_and_log([sys.executable, "-m", "pip", "install", "-c", str(constraints), str(wheel)],
                        out / "dependencies.log", cwd=temp, env=os.environ.copy(), timeout=360)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "",
                   "PYTHONPATH": os.pathsep.join((str(source), str(repo / ROOT)))}
            run_and_log([sys.executable, "-m", "unittest", "discover", "-s", str(source), "-p", "test_mce001.py"],
                        out / "cpu-tests.log", cwd=repo, env=env, timeout=180)
            from mce001 import BUDGET, LIMITS, LIMITATIONS, ROUTER, aggregate, report
            from mce001_dataset import FIXTURES, load
            render = report
            _, _, manifest = load(args.mode)
            for mode in ("fast", "full"):
                shutil.copy2(FIXTURES / f"{mode}-manifest.json", out / f"{mode}-manifest.json")
            shutil.copy2(FIXTURES / f"{args.mode}.jsonl", out / "frozen-fixture.jsonl")
            binding = dict(source_commit=args.source_commit, dataset_sha256=manifest["dataset_sha256"],
                           mode=args.mode, generation_budget=BUDGET, addressing=vars(ROUTER))
            write(out / "backbone_limitations.json", LIMITATIONS)
            checkpoint = out / "mce001_checkpoint"
            restore_checkpoint(checkpoint, args.resume_dir, binding)
            identity.update(binding, gpu_uuids=devices, wheel_sha256=digest(wheel))
            identity_file = out / "execution-identity.json"
            write(identity_file, identity)
            deadline = started + LIMITS[args.mode]
            for stage in ("a", "b"):
                phase(out, repo, source, checkpoint, identity_file, args.mode, "pilot", stage, devices, deadline)
            timed = forecast(checkpoint, args.mode, deadline)
            write(out / "pilot_timing.json", timed)
            print("MCE001_REAL_T4_TIMING", json.dumps(timed), flush=True)
            if timed["projected_remaining_seconds"] > timed["remaining_budget_seconds"]:
                raise TimeoutError("Eight-case timing gate predicts exceeding the frozen execution budget")
            for stage in ("a", "b"):
                phase(out, repo, source, checkpoint, identity_file, args.mode, "all", stage, devices, deadline)
            decision.update(aggregate(checkpoint, out, args.mode, identity))
        except Exception as exc:
            error = exc
            decision["diagnosis"] = f"{type(exc).__name__}: {exc}"
        decision.update(identity, elapsed_seconds=time.monotonic() - started)
        write(out / "decision.json", decision)
        (out / "report.md").write_text(render(out, decision) if render else decision["diagnosis"] + "\n",
                                       encoding="utf-8")
        publication_start = time.monotonic()
        publish(repo, out, label, identity)
        print("MCE001_ARCHIVE_SECONDS", round(time.monotonic() - publication_start, 2), flush=True)
        if error is not None:
            raise RuntimeError("MCE001 retained its checkpoint and published its incomplete result") from error


if __name__ == "__main__":
    main()
