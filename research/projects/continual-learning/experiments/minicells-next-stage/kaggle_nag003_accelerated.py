"""Run NAG003 FAST or FULL with two isolated T4 workers on Kaggle."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from kaggle_natural_answer_generalization import (
    APP, ROOT, checked_source, digest, git_output, run, run_and_log, verified_publication, write,
)

FORMAT = "minicells.nag003.accelerated.v1"
NAME = "minicells-natural-answer-generalization-003"
ENGINE = "nag003_accelerated.py"
BUDGET_SECONDS = {"fast": 3600, "full": 21600}


def gpu_ids():
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,compute_cap", "--format=csv,noheader,nounits"],
        text=True, timeout=20)
    ids = [uuid for line in raw.splitlines() for uuid, name, cap in [list(map(str.strip, line.split(",")))]
           if name == "Tesla T4" and cap == "7.5"]
    if len(ids) != 2 or len(set(ids)) != 2:
        raise RuntimeError("This launcher requires two visible Tesla T4 devices")
    return ids


def run_phase(repo, source_dir, output, work, identity, gpus, mode, phase, deadline):
    with ExitStack() as stack:
        processes = []
        try:
            for worker, gpu in enumerate(gpus):
                path = output / f"worker-{worker}-{phase}.log"
                writer = stack.enter_context(path.open("w", encoding="utf-8"))
                reader = stack.enter_context(path.open(encoding="utf-8", errors="replace"))
                args = [sys.executable, "-u", str(source_dir / ENGINE), str(output), "--repo", str(repo),
                        "--work", str(work), "--identity", str(identity), "--mode", mode,
                        "--worker", str(worker), "--phase", phase]
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
                process = subprocess.Popen(args, cwd=repo, env=env, stdout=writer,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                processes.append((process, reader))
            while True:
                codes = [process.poll() for process, _ in processes]
                for _, reader in processes:
                    print(reader.read(), end="", flush=True)
                if any(code for code in codes if code is not None):
                    raise RuntimeError(f"NAG003 {phase} worker failure: {codes}")
                if all(code is not None for code in codes):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"NAG003 {mode.upper()} reached its execution budget")
                time.sleep(2)
        finally:
            for process, _ in processes:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def publish(repo, output, label, identity):
    from scripts.research.publish_experiment_results import ExperimentSpec, prepare_artifacts, push_results

    names = sorted(f.name for f in output.iterdir() if f.is_file()
                   and re.fullmatch(r"(?:[a-zA-Z0-9_-]+)[.](?:jsonl?|md|log)", f.name)
                   and f.name not in {"manifest.json", "publication_receipt.json"})
    hashes = {name: digest(output / name) for name in names}
    branch = "kaggle/" + label
    artifact = f"artifacts/experiments/{NAME}-{identity['mode']}/{identity['run_id']}"
    relative = f"results/{label}"
    write(output / "manifest.json", dict(identity, artifacts_sha256=hashes, publication_branch=branch))
    names.append("manifest.json")
    with ZipFile(output / "publication-recovery.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(output / name, name)
    staged = repo / relative
    staged.mkdir(parents=True)
    for name in names:
        shutil.copy2(output / name, staged / name)
    run("git", "sparse-checkout", "add", artifact, cwd=repo, timeout=120)
    bundle = prepare_artifacts(repo, label, ExperimentSpec(relative, artifact, tuple(names), branch, FORMAT),
                               identity["script_version_id"])
    push_results(repo, bundle, label, branch, "GITHUB_TOKEN", "origin/main")
    commit = git_output(repo, "rev-parse", "HEAD").strip()
    verified_publication(repo, branch, commit, artifact, hashes, digest(output / "manifest.json"))
    write(output / "publication_receipt.json", dict(branch=branch, commit=commit))
    print(f"NAG003_{identity['mode'].upper()}_PUBLISHED {branch} {commit}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--mode", choices=("fast", "full"), default="fast")
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{40}", args.source_commit):
        parser.error("Expected a pinned source SHA")
    started = time.monotonic()
    src = args.source_commit
    mode = args.mode
    run_id = uuid4().hex[:12]
    label = f"{NAME}-{mode}-{run_id}"
    out = Path("/kaggle/working") / label
    out.mkdir()
    script_id = os.getenv("KAGGLE_SCRIPT_VERSION_ID") or None
    identity = dict(source_commit=src, script_version_id=script_id, mode=mode, run_id=run_id)
    with TemporaryDirectory(prefix="nag003-accelerated-") as temp_name:
        temp = Path(temp_name)
        repo = temp / "source"
        identity["git_tree"] = checked_source(repo, src)
        source_dir = repo / ROOT
        for name in (Path(__file__).name, "kaggle_natural_answer_generalization.py"):
            if digest(Path(__file__).with_name(name)) != digest(source_dir / name):
                raise RuntimeError("Launcher does not match pinned source")
        sys.path[:0] = [str(repo), str(source_dir)]
        from scripts.research.publish_experiment_results import load_github_token
        load_github_token("GITHUB_TOKEN")
        decision = dict(identity, experiment=label, format=FORMAT, status="INCONCLUSIVE",
                        engineering_status="FAIL", scientific_status="NOT_EVALUATED")
        failure = None
        report = None
        try:
            gpus = gpu_ids()
            constraints = temp / "constraints.txt"
            constraints.write_text(f"torch=={version('torch')}\ntriton=={version('triton')}\n")
            run_and_log([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                         str(repo / APP), "--wheel-dir", str(temp)], out / "wheel.log",
                        cwd=temp, env=os.environ.copy(), timeout=180)
            wheel, = temp.glob("minicells_native_sdk-0.1.0-*.whl")
            identity["wheel_sha256"] = digest(wheel)
            run_and_log([sys.executable, "-m", "pip", "install", "-c", str(constraints), str(wheel)],
                        out / "dependencies.log", cwd=temp, env=os.environ.copy(), timeout=360)
            run_and_log([sys.executable, "-m", "unittest", "discover", "-s", str(source_dir),
                         "-p", "test_nag003_accelerated.py"], out / "cpu-tests.log", cwd=temp,
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=180)
            from nag003_accelerated import aggregate, report
            from nag003_fast_fixture import panels
            from natural_answer_generalization_003 import HISTORY_COMMIT, archive_history
            from natural_answer_generalization_003_fixture import jsonl_bytes
            run("git", "fetch", "--filter=blob:none", "--depth=1", "origin", HISTORY_COMMIT, cwd=repo, timeout=180)
            historic = archive_history(repo)
            (out / "nag002-archive.jsonl").write_bytes(jsonl_bytes(list(historic.values())))
            cases, restart = panels(mode)
            (out / "fixture.jsonl").write_bytes(jsonl_bytes(cases))
            identity.update(dataset_sha256=digest(out / "fixture.jsonl"), restart_ids=sorted(restart),
                            gpu_uuids=gpus, launcher_sha256=digest(Path(__file__)),
                            evaluator_sha256=digest(source_dir / ENGINE))
            write(out / "execution-identity.json", identity)
            with TemporaryDirectory(prefix="nag003-state-", dir=out.parent) as scratch:
                work = Path(scratch)
                for phase in ("a", "b"):
                    run_phase(repo, source_dir, out, work, out / "execution-identity.json", gpus, mode,
                              phase, started + BUDGET_SECONDS[mode])
            decision.update(aggregate(argparse.Namespace(mode=mode, output=out)))
        except Exception as exc:
            failure = exc
            decision["diagnosis"] = f"{type(exc).__name__}: {exc}"
        decision.update(identity, elapsed_seconds=time.monotonic() - started)
        write(out / "decision.json", decision)
        write(out / "result.json", decision)
        (out / "report.md").write_text(report(out, decision) if report else decision["diagnosis"] + "\n",
                                       encoding="utf-8")
        publish(repo, out, label, identity)
        if failure is not None:
            raise RuntimeError("Evaluation incomplete. See the published log.") from failure


if __name__ == "__main__":
    main()
