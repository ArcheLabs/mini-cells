"""Kaggle Script entry for the public SDK 0.1 engineering smoke."""
from hashlib import file_digest
from importlib.metadata import version
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import monotonic
from uuid import uuid4

APP = "apps/mom-native-cells"
BRANCH = "codex/minicells-python-sdk-01"
ORIGIN = "https://github.com/ArcheLabs/mini-cells.git"
FLA = "flash_linear_attention-0.2.2-py3-none-any.whl"
FLA_SHA256 = "b6a62b140209d1350861d768e9acb3786548a47960cc324aca39de940ca6b83f"
KINDS = ("340m", "1.3b")
FORMAT = "minicells.python-sdk.01.release-smoke.v1"
EVIDENCE = ("generation.jsonl", "identity.json", "export.json", "author-gates.json",
            "restore-gates.json", "smoke-decision.json")


def run(*args, **options):
    return subprocess.run(args, check=True, **options)


def execute(scratch, source, output):
    probe = (
        "import torch; "
        "assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == 'Tesla T4' "
        "and torch.cuda.get_device_capability(0) == (7, 5), 'Expose a Tesla T4'"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    run(sys.executable, "-I", "-c", probe, timeout=30, env=env)
    constraints = scratch / "cuda-constraints.txt"
    constraints.write_text("".join(f"{package}=={version(package)}\n" for package in ("torch", "triton")))
    pip = (sys.executable, "-m", "pip")
    run(*pip, "download", "--only-binary=:all:", "--no-deps", "--timeout", "20",
        "--retries", "2", "--dest", str(scratch), "flash-linear-attention==0.2.2", timeout=120)
    wheel = scratch / FLA
    with wheel.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != FLA_SHA256:
            raise ValueError("FLA wheel checksum mismatch")
    run(*pip, "install", "--timeout", "20", "--retries", "2", "-c", str(constraints),
        str(wheel), f"{source}[mom]", timeout=240)
    for kind in KINDS:
        run(sys.executable, "-I", str(source / APP / "sdk_01_smoke.py"),
            str(output / kind), "--model", kind, timeout=2400,
            env=env)


def main():
    start = monotonic()
    recovered = os.getenv("SDK01_RECOVERED_RESULTS")
    if recovered:
        output = Path(recovered).resolve()
        run_id = output.name
        if not re.fullmatch(r"minicells-python-sdk-01-[0-9a-f]{12}", run_id):
            raise ValueError("Recovered folder must retain its original SDK smoke run ID")
        result = json.loads((output / "decision.json").read_text())
        if result.get("format") != FORMAT or not re.fullmatch(r"[0-9a-f]{40}", result.get("source_commit", "")):
            raise ValueError("Recovered folder lacks its original SDK smoke decision")
    else:
        run_id = "minicells-python-sdk-01-" + uuid4().hex[:12]
        output = Path("/kaggle/working") / run_id
        output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="minicells-sdk-01-") as directory:
        scratch = Path(directory)
        source = scratch / "source"
        run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
            "--branch", BRANCH, ORIGIN, str(source), timeout=180)
        run("git", "sparse-checkout", "set", APP, "src", "scripts/research", cwd=source, timeout=180)
        sha = run("git", "rev-parse", "HEAD", cwd=source, text=True, capture_output=True).stdout.strip()
        sys.path.insert(0, str(source))
        from scripts.research.publish_experiment_results import (
            ExperimentSpec, load_github_token, prepare_artifacts, push_results)
        load_github_token("GITHUB_TOKEN")
        if recovered:
            if result["source_commit"] != sha:
                raise ValueError("Recovered smoke must be published using its original source commit")
        else:
            result = evaluate(scratch, source, output, start, sha)
        publish(source, output, run_id, result, ExperimentSpec, prepare_artifacts, push_results)


def evaluate(scratch, source, output, start, sha):
    version_id = os.getenv("KAGGLE_SCRIPT_VERSION_ID")
    diagnosis = "GPU engineering smoke completed. Human review of generated answers is pending."
    status = "GPU_SMOKE_COMPLETE"
    try:
        execute(scratch, source, output)
    except (subprocess.SubprocessError, OSError, RuntimeError, ValueError) as exc:
        status = "BLOCKED"
        diagnosis = f"GPU smoke stopped: {type(exc).__name__}: {exc}"
        print(diagnosis, flush=True)
    result = dict(format=FORMAT, source_commit=sha, status=status, diagnosis=diagnosis,
                  script_version_id=version_id, elapsed_seconds=monotonic() - start,
                  scientific_status="DEVELOPMENT_ONLY", generation_review="PENDING",
                  returncode=int(status == "BLOCKED"), fla_wheel_sha256=FLA_SHA256)
    (output / "decision.json").write_text(json.dumps(result, indent=2))

    return result


def publish(source, output, run_id, result, experiment_spec, prepare_artifacts, push_results):
    status, sha = result["status"], result["source_commit"]
    if status == "GPU_SMOKE_COMPLETE" and any(not (output / kind / name).is_file()
                                              for kind in KINDS for name in EVIDENCE):
        raise FileNotFoundError("Completed smoke is missing required evidence")
    relative = "results/" + run_id
    curated = source / relative
    curated.mkdir(parents=True)
    shutil.copyfile(output / "decision.json", curated / "decision.json")
    for kind in KINDS:
        for name in EVIDENCE:
            src = output / kind / name
            if src.is_file():
                target = curated / kind / name
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(src, target)
    artifact = "artifacts/experiments/" + run_id
    branch = "kaggle/" + run_id
    files = tuple(sorted(path.relative_to(curated).as_posix()
                         for path in curated.rglob("*") if path.is_file()))
    run("git", "sparse-checkout", "add", artifact, cwd=source, timeout=120)
    spec = experiment_spec(relative, artifact, files, branch, FORMAT)
    destination = prepare_artifacts(source, run_id, spec, result["script_version_id"])
    push_results(source, destination, run_id, branch, "GITHUB_TOKEN", "origin/main")
    print(json.dumps(dict(status=status, artifact_branch=branch, source_commit=sha)), flush=True)
    if status == "BLOCKED":
        raise RuntimeError("SDK 0.1 GPU smoke incomplete. See the published decision.")


if __name__ == "__main__":
    main()
