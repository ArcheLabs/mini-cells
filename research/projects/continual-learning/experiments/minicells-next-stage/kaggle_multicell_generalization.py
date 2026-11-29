"""Run MINICELLS-MULTICELL-GENERALIZATION-001 once on one Tesla T4."""
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

SOURCE = "https://github.com/ArcheLabs/mini-cells.git"
BRANCH = "codex/minicells-multicell-generalization-001"
ROOT = "research/projects/continual-learning/experiments/minicells-next-stage"
APP = "apps/mom-native-cells"
OUTPUT = Path("/kaggle/working")
NAME = "minicells-multicell-generalization-001"
FORMAT = "minicells.multicell.generalization-001.v1"
REQUIRED = {"decision.json", "manifest.json", "result.json", "report.md",
            "development_fixture.json", "holdout_fixture.json", "fixture_manifest.json",
            "environment.json", "tokenizer_preflight.json", "selection_policy.json",
            "development_rows.jsonl", "holdout_rows.jsonl", "metrics.json"}


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def t4_uuid():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,compute_cap", "--format=csv,noheader,nounits"],
        text=True, timeout=15)
    for line in output.splitlines():
        uuid, device, capability = (part.strip() for part in line.split(","))
        if device == "Tesla T4" and capability == "7.5":
            return uuid
    raise RuntimeError("One visible Tesla T4 is required")


def main():
    run_id = uuid4().hex[:12]
    label = f"{NAME}-{run_id}"
    out = OUTPUT / label
    with TemporaryDirectory(prefix=f"{NAME}-") as temp:
        temp = Path(temp)
        repo = temp / "source"
        run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
            "--branch", BRANCH, SOURCE, str(repo), timeout=180)
        run("git", "sparse-checkout", "set", ROOT, APP, "scripts/research",
            cwd=repo, timeout=180)
        sys.path.insert(0, str(repo))
        from scripts.research.publish_experiment_results import (
            ExperimentSpec, load_github_token, prepare_artifacts, push_results, remote_branch_sha,
        )

        load_github_token("GITHUB_TOKEN")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        version_id = os.getenv("KAGGLE_SCRIPT_VERSION_ID")
        wheel_hash = None
        action_error = None
        try:
            gpu = t4_uuid()
            constraints = temp / "constraints.txt"
            constraints.write_text(f"torch=={version('torch')}\ntriton=={version('triton')}\n",
                                   encoding="utf-8")
            run(sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                str(repo / APP), "--wheel-dir", str(temp), timeout=180)
            wheel, = temp.glob("minicells_native_sdk-0.1.0-*.whl")
            wheel_hash = sha256(wheel.read_bytes()).hexdigest()
            run(sys.executable, "-m", "pip", "install", "-c", str(constraints), str(wheel), timeout=300)
            with (temp / "cpu-tests.log").open("w", encoding="utf-8") as log:
                run(sys.executable, "-m", "unittest", "discover", "-s", str(repo / ROOT),
                    "-p", "test_*.py", cwd=temp, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=120)
            print("MULTICELL_GENERALIZATION_CPU_TESTS_PASS", flush=True)
            run(sys.executable, "-u", str(repo / ROOT / "multicell_generalization.py"), str(out), cwd=temp,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, timeout=14400)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            action_error = f"{type(exc).__name__}: {exc}"

        receipt = out / "decision.json"
        if receipt.exists():
            decision = json.loads(receipt.read_text(encoding="utf-8"))
        else:
            out.mkdir(parents=True, exist_ok=True)
            decision = dict(format=FORMAT, status="FAIL", engineering_status="FAIL",
                            experiment="MINICELLS-MULTICELL-GENERALIZATION-001", functional_status="NOT_RUN",
                            diagnosis=action_error or "Missing experiment decision",
                            capacity_status="NOT_RUN_BY_SCOPE")
        if decision["engineering_status"] == "PASS":
            missing = sorted(name for name in REQUIRED if not (out / name).is_file())
            if missing:
                decision.update(status="FAIL", engineering_status="FAIL", functional_status="INCONCLUSIVE",
                                diagnosis=f"Missing artifacts: {', '.join(missing)}")
        decision.update(source_commit=commit, script_version_id=version_id, wheel_sha256=wheel_hash,
                        scientific_status="DEVELOPMENT_ONLY")
        receipt.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
        tests = temp / "cpu-tests.log"
        if tests.exists():
            shutil.copy2(tests, out / tests.name)
        manifest = out / "manifest.json"
        data = {"artifacts_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                                    for p in out.iterdir() if p.is_file() and p != manifest
                                    and p.suffix != ".tmp"}}
        manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

        relative = f"results/{label}"
        artifact = f"artifacts/experiments/{NAME}/{run_id}"
        branch = f"kaggle/{label}"
        shutil.copytree(out, repo / relative, ignore=shutil.ignore_patterns("work", "*.tmp"))
        run("git", "sparse-checkout", "add", artifact, cwd=repo, timeout=120)
        files = tuple(sorted(path.name for path in (repo / relative).iterdir() if path.is_file()))
        spec = ExperimentSpec(relative, artifact, files, branch, FORMAT)
        bundle = prepare_artifacts(repo, label, spec, version_id)
        try:
            push_results(repo, bundle, label, branch, "GITHUB_TOKEN", "origin/main")
        except (OSError, RuntimeError, subprocess.SubprocessError):
            print("Retrying publication from the completed acceptance bundle.", flush=True)
            push_results(repo, bundle, label, branch, "GITHUB_TOKEN", "origin/main")
        pushed = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        remote_sha = remote_branch_sha(repo, branch)
        if remote_sha != pushed:
            raise RuntimeError(f"Could not verify the published commit on {branch}")
        print(f"REMOTE_SHA_VERIFIED {remote_sha}", flush=True)
        print(f"Published: {branch} ({decision['status']})", flush=True)
        print(f"FUNCTIONAL_STATUS={decision['functional_status']}", flush=True)
        if action_error or decision["engineering_status"] != "PASS":
            raise SystemExit("Multi-Cell Generalization 001 did not complete. See the published decision.")


if __name__ == "__main__":
    main()
