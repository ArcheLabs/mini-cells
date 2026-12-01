"""Kaggle Python Script. Enable Internet, T4 and the existing GITHUB_TOKEN secret."""
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import monotonic
from uuid import uuid4

BRANCH = "codex/sdk-generation-parity-001"
REPO = "https://github.com/ArcheLabs/mini-cells.git"
APP = "apps/mom-native-cells"
FORMAT = "minicells.sdk.generation-parity.001.v1"
FLA_SHA = "b6a62b140209d1350861d768e9acb3786548a47960cc324aca39de940ca6b83f"


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def execute(root, source, output):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    run(sys.executable, "-I", "-c",
        "import torch; assert torch.cuda.device_count() == 1 and "
        "torch.cuda.get_device_capability(0) == (7, 5), 'Expose one Tesla T4'", env=env, timeout=30)
    constraints = root / "cuda-constraints.txt"
    constraints.write_text("".join(f"{p}=={version(p)}\n" for p in ("torch", "triton")))
    pip = (sys.executable, "-m", "pip")
    run(*pip, "download", "--no-deps", "--only-binary=:all:", "--dest", str(root),
        "flash-linear-attention==0.2.2", timeout=120)
    wheel = root / "flash_linear_attention-0.2.2-py3-none-any.whl"
    with wheel.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != FLA_SHA:
            raise ValueError("FLA wheel checksum mismatch")
    run(*pip, "install", "-c", str(constraints), str(wheel), f"{source}[mom]", timeout=240)
    run(sys.executable, "-I", str(source / APP / "sdk_generation_parity.py"),
        str(output / "diagnostic"), str(root), env=env, timeout=7200)


def main():
    started = monotonic()
    name = "minicells-sdk-generation-parity-001-" + uuid4().hex[:12]
    output = Path("/kaggle/working") / name
    output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="minicells-sdk-parity-") as directory:
        root = Path(directory)
        source = root / "source"
        run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
            "--branch", BRANCH, REPO, str(source), timeout=180)
        run("git", "sparse-checkout", "set", APP, "src", "scripts/research", cwd=source, timeout=180)
        # Old sparse worktrees can omit the root packaging files.
        run("git", "checkout", "--ignore-skip-worktree-bits", "HEAD", "--",
            "pyproject.toml", "README.md", "LICENSE", cwd=source, timeout=120)
        commit = run("git", "rev-parse", "HEAD", cwd=source, capture_output=True, text=True).stdout.strip()
        sys.path.insert(0, str(source))
        from scripts.research.publish_experiment_results import (
            ExperimentSpec, load_github_token, prepare_artifacts, push_results,
        )
        load_github_token("GITHUB_TOKEN")
        status = "DIAGNOSTIC_COMPLETE"
        reason = "Per-step BASE parity and 340M restoration evidence recorded."
        try:
            execute(root, source, output)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            status, reason = "BLOCKED", f"{type(exc).__name__}: {exc}"
            print(reason, flush=True)
        staged = source / "results" / name
        staged.mkdir(parents=True)
        diagnostics = output / "diagnostic"
        raw_logits = {}
        for item in sorted(diagnostics.glob("*")):
            if item.suffix == ".json":
                shutil.copyfile(item, staged / item.name)
            elif item.suffix == ".safetensors":
                with item.open("rb") as stream:
                    raw_logits[item.name] = file_digest(stream, "sha256").hexdigest()
        result = dict(format=FORMAT, status=status, diagnosis=reason, source_commit=commit,
                      returncode=int(status == "BLOCKED"), scientific_status="DEVELOPMENT_ONLY",
                      elapsed_seconds=monotonic() - started, budget=48, raw_logits_sha256=raw_logits,
                      release_gate="BLOCKED_GENERATION_QUALITY")
        (output / "decision.json").write_text(json.dumps(result, indent=2))
        shutil.copyfile(output / "decision.json", staged / "decision.json")
        artifact, branch = "artifacts/experiments/" + name, "kaggle/" + name
        run("git", "sparse-checkout", "add", artifact, cwd=source, timeout=120)
        spec = ExperimentSpec("results/" + name, artifact, tuple(sorted(x.name for x in staged.iterdir())),
                              branch, FORMAT)
        location = prepare_artifacts(source, name, spec, os.getenv("KAGGLE_SCRIPT_VERSION_ID"))
        push_results(source, location, name, branch, "GITHUB_TOKEN", "origin/main")
        if status == "BLOCKED":
            raise RuntimeError("Diagnostic incomplete. See published decision.")


if __name__ == "__main__":
    main()
