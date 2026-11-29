"""Run and publish the native natural memory development vertical slice on Kaggle."""
import argparse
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

SOURCE = "https://github.com/ArcheLabs/mini-cells.git"
ROOT = "research/projects/continual-learning/experiments/minicells-next-stage"
APP = "apps/mom-native-cells"
NAME = "minicells-native-natural-memory-001"
FORMAT = "minicells.native-natural-memory-001.v1"
REQUIRED = {
    "decision.json", "result.json", "report.md", "manifest.json", "environment.json",
    "restore_reference.json", "restore_result.json", "ar002_shared_parity.json",
    "fixture_manifest.json", "training_fixture.json", "development_fixture.json",
    "training_rows.jsonl", "development_rows.jsonl", "development_policy.json",
    "metrics.json", "cpu-tests.log", "preparation.log", "execution.log",
}
RUN_LIMIT_SECONDS = 21600


def immutable_version(supplied, injected):
    if injected and supplied and supplied != injected:
        raise ValueError("Supplied scriptVersionId disagrees with Kaggle's environment")
    value = injected or supplied
    if not value or re.fullmatch(r"[1-9][0-9]*", value) is None:
        raise ValueError("Use --script-version-id with the actual Kaggle scriptVersionId from saved version metadata")
    return value, "KAGGLE_SCRIPT_VERSION_ID" if injected else "explicit_saved_notebook_metadata"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def git_output(repo, *args, text=True):
    return subprocess.check_output(["git", *args], cwd=repo, text=text, timeout=120)


def checked_source(repo, source_commit):
    run("git", "init", "-q", str(repo), timeout=60)
    run("git", "remote", "add", "origin", SOURCE, cwd=repo, timeout=60)
    run("git", "sparse-checkout", "init", "--cone", cwd=repo, timeout=60)
    run("git", "sparse-checkout", "set", ROOT, APP, "scripts/research", cwd=repo, timeout=120)
    run("git", "config", "remote.origin.promisor", "true", cwd=repo, timeout=60)
    run("git", "config", "remote.origin.partialclonefilter", "blob:none", cwd=repo, timeout=60)
    run("git", "fetch", "--filter=blob:none", "--depth=1", "origin", source_commit, cwd=repo, timeout=180)
    run("git", "checkout", "--detach", "FETCH_HEAD", cwd=repo, timeout=120)
    if git_output(repo, "rev-parse", "HEAD").strip() != source_commit:
        raise RuntimeError("Checked-out source differs from the pinned Git commit")
    return git_output(repo, "rev-parse", "HEAD^{tree}").strip()


def t4_properties():
    data = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,compute_cap,driver_version",
                                    "--format=csv,noheader,nounits"], text=True, timeout=20)
    for line in data.splitlines():
        gpu, name, cap, driver = (part.strip() for part in line.split(","))
        if name == "Tesla T4" and cap == "7.5":
            return dict(gpu_uuid=gpu, gpu_model=name, capability=cap, driver_version=driver)
    raise RuntimeError("No Tesla T4 with compute capability 7.5 is visible")


def run_and_log(args, log, *, env, cwd, timeout):
    deadline = time.monotonic() + timeout
    with log.open("w", encoding="utf-8") as destination, log.open(encoding="utf-8", errors="replace") as reader:
        process = subprocess.Popen(args, cwd=cwd, env=env, stdout=destination, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(args, timeout)
                print(reader.read(), end="", flush=True)
                time.sleep(2)
            print(reader.read(), end="", flush=True)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, args)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def fail_receipt(identity, error):
    return dict(identity, format=FORMAT, experiment=NAME.upper(), status="INCONCLUSIVE",
                engineering_status="ENGINEERING_FAIL", functional_status="NOT_EVALUATED",
                scientific_status="NOT_EVALUATED", holdout_status="NOT_EVALUATED",
                diagnosis=f"ENGINEERING_FAIL — {error}", next_action="Inspect the execution log.")


def verified_publication(repo, branch, commit, artifact, expected_hashes, manifest_hash):
    run("git", "fetch", "--depth=1", "origin", f"refs/heads/{branch}", cwd=repo, timeout=180)
    if git_output(repo, "rev-parse", "FETCH_HEAD").strip() != commit:
        raise RuntimeError("The fetched result branch differs from the publication commit")
    hashes = {**expected_hashes, "manifest.json": manifest_hash}
    for name, expected in hashes.items():
        contents = git_output(repo, "show", f"{commit}:{artifact}/{name}", text=False)
        if sha256(contents).hexdigest() != expected:
            raise RuntimeError(f"Remote publication hash mismatch for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--script-version-id")
    args = parser.parse_args()
    if re.fullmatch(r"[0-9a-f]{40}", args.source_commit) is None:
        parser.error("--source-commit must be the source's 40-character Git SHA")
    try:
        script_version, version_origin = immutable_version(args.script_version_id, os.getenv("KAGGLE_SCRIPT_VERSION_ID"))
    except ValueError as exc:
        parser.error(str(exc))

    started = time.monotonic()
    run_id = uuid4().hex[:12]
    label = f"{NAME}-{run_id}"
    out = Path("/kaggle/working") / label
    out.mkdir(parents=True, exist_ok=False)
    branch = f"kaggle/{label}"
    identity = dict(source_commit=args.source_commit, script_version_id=script_version,
                    version_origin=version_origin, publication_branch=branch)
    with TemporaryDirectory(prefix=f"{NAME}-") as directory:
        temp = Path(directory)
        repo = temp / "source"
        git_tree = checked_source(repo, args.source_commit)
        source_dir = repo / ROOT
        launcher_hash = digest(Path(__file__))
        if digest(source_dir / Path(__file__).name) != launcher_hash:
            raise RuntimeError("Running launcher differs from the verified source commit")
        sys.path.insert(0, str(repo))
        from scripts.research.publish_experiment_results import (
            ExperimentSpec, load_github_token, prepare_artifacts, push_results, remote_branch_sha,
        )

        load_github_token("GITHUB_TOKEN")
        identity.update(git_tree=git_tree, launcher_sha256=launcher_hash,
                        experiment_script_sha256=digest(source_dir / "native_natural_memory.py"),
                        dataset_generator_sha256=digest(source_dir / "native_natural_memory_fixture.py"),
                        protocol_sha256=digest(source_dir / "NATIVE-NATURAL-MEMORY-001-REPORT.md"))

        action_error = None
        try:
            identity.update(t4_properties())
            constraints = temp / "constraints.txt"
            constraints.write_text(f"torch=={version('torch')}\ntriton=={version('triton')}\n", encoding="utf-8")
            run(sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                str(repo / APP), "--wheel-dir", str(temp), timeout=180)
            wheel, = temp.glob("minicells_native_sdk-0.1.0-*.whl")
            identity["wheel_sha256"] = digest(wheel)
            members = {key: identity[key] for key in ("source_commit", "git_tree", "launcher_sha256",
                       "experiment_script_sha256", "dataset_generator_sha256", "protocol_sha256", "wheel_sha256")}
            identity["execution_bundle_members"] = members
            identity["execution_bundle_sha256"] = sha256(json.dumps(
                members, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            run(sys.executable, "-m", "pip", "install", "-c", str(constraints), str(wheel), timeout=300)
            tests = out / "cpu-tests.log"
            run_and_log([sys.executable, "-m", "unittest", "discover", "-s", str(source_dir), "-p", "test_*.py"],
                        tests, cwd=temp, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=240)
            print("NATIVE_MEMORY_CPU_TESTS_PASS", flush=True)
            provenance = temp / "provenance.json"
            write(provenance, identity)
            for stage, log_name in (("prepare", "preparation.log"), ("development", "execution.log")):
                remaining = RUN_LIMIT_SECONDS - (time.monotonic() - started)
                if remaining <= 0:
                    raise RuntimeError("Development run exceeded its time limit")
                run_and_log([sys.executable, "-u", str(source_dir / "native_natural_memory.py"), stage, str(out),
                             "--provenance", str(provenance)], out / log_name, cwd=temp,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": identity["gpu_uuid"]}, timeout=remaining)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            action_error = f"{type(exc).__name__}: {exc}"

        receipt = out / "decision.json"
        decision = (json.loads(receipt.read_text(encoding="utf-8")) if receipt.exists()
                    else fail_receipt(identity, action_error or "No decision was written"))
        if decision["engineering_status"] == "PASS":
            missing = REQUIRED - {"manifest.json"} - {path.name for path in out.iterdir() if path.is_file()}
            if missing or action_error:
                decision = fail_receipt(identity, action_error or f"Missing artifacts: {', '.join(sorted(missing))}")
        if not (out / "report.md").exists():
            (out / "report.md").write_text(f"# {NAME.upper()}\n\n{decision['diagnosis']}\n", encoding="utf-8")
        if not (out / "result.json").exists() or decision["engineering_status"] == "ENGINEERING_FAIL":
            write(out / "result.json", decision)
        write(receipt, decision)
        hashes = {path.name: digest(path) for path in out.iterdir()
                  if path.is_file() and path.name != "manifest.json" and path.suffix != ".tmp"}
        manifest = out / "manifest.json"
        write(manifest, dict(artifacts_sha256=hashes, source_commit=args.source_commit, script_version_id=script_version))
        relative = f"results/{label}"
        artifact = f"artifacts/experiments/{NAME}/{run_id}"
        shutil.copytree(out, repo / relative, ignore=shutil.ignore_patterns("work", "registry", "imported", "evaluation", "restore.bundle", "*.tmp"))
        run("git", "sparse-checkout", "add", artifact, cwd=repo, timeout=120)
        spec = ExperimentSpec(relative, artifact, tuple(sorted({*hashes, "manifest.json"})), branch, FORMAT)
        bundle = prepare_artifacts(repo, label, spec, script_version)
        try:
            push_results(repo, bundle, label, branch, "GITHUB_TOKEN", "origin/main")
        except (OSError, RuntimeError, subprocess.SubprocessError):
            print("Retrying publication of the recorded run.", flush=True)
            push_results(repo, bundle, label, branch, "GITHUB_TOKEN", "origin/main")
        commit = git_output(repo, "rev-parse", "HEAD").strip()
        if remote_branch_sha(repo, branch) != commit:
            raise RuntimeError("Remote publication commit could not be verified")
        try:
            verified_publication(repo, branch, commit, artifact, hashes, digest(manifest))
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            write(out / "publication_receipt.json", dict(source_commit=args.source_commit,
                  artifact_publication_commit=commit, status="INCONCLUSIVE", engineering_status="ENGINEERING_FAIL",
                  diagnosis=f"Remote publication verification failed: {type(exc).__name__}: {exc}"))
            raise
        publication = dict(source_commit=args.source_commit, artifact_publication_commit=commit,
                           manifest_sha256=digest(manifest), publication_branch=branch, verified_files=len(hashes) + 1)
        write(out / "publication_receipt.json", publication)
        print(json.dumps(publication), flush=True)
        print(f"NATIVE_MEMORY_STATUS={decision['status']} HOLDOUT={decision.get('holdout_status', 'NOT_EVALUATED')}", flush=True)
        if decision["engineering_status"] != "PASS":
            raise SystemExit("The run stopped before completing the development slice. See the published decision.")


if __name__ == "__main__":
    main()
