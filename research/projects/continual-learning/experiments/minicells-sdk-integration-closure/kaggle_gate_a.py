"""Kaggle Python Script for SDK Integration Closure Gate A."""
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4

REPO = "https://github.com/ArcheLabs/mini-cells.git"
BRANCH = "codex/sdk-integration-closure"
RESEARCH = "research/projects/continual-learning/experiments"
EXPERIMENT = RESEARCH + "/minicells-sdk-integration-closure"
FORMAT = "minicells.sdk.integration-closure.gate-a.v1"
FLA_SHA256 = "b6a62b140209d1350861d768e9acb3786548a47960cc324aca39de940ca6b83f"


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def install_runtime(source, scratch, commit):
    experiment = source / EXPERIMENT
    frozen = json.loads((experiment / "environment-manifest.json").read_text())
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "SDK_CLOSURE_SOURCE_COMMIT": commit}
    for package in ("torch", "triton"):
        if version(package) != frozen["dependencies"][package]:
            raise RuntimeError(f"Kaggle {package} differs from the frozen release stack")
    run(sys.executable, "-I", "-c",
        "import torch; assert (torch.cuda.device_count(), torch.cuda.get_device_name(0), "
        "torch.cuda.get_device_capability(0), torch.version.cuda) == (1, 'Tesla T4', (7, 5), '13.0')",
        env=env, timeout=30)
    constraints = scratch / "constraints.txt"
    constraints.write_text("".join(f"{name}=={v}\n" for name, v in frozen["dependencies"].items()))
    pip = (sys.executable, "-m", "pip")
    run(*pip, "download", "--no-deps", "--only-binary=:all:", "--dest", str(scratch),
        "flash-linear-attention==0.2.2", timeout=120)
    wheel = scratch / "flash_linear_attention-0.2.2-py3-none-any.whl"
    with wheel.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != FLA_SHA256:
            raise ValueError("FLA wheel checksum differs from prior SDK run")
    run(*pip, "install", "-c", str(constraints), str(wheel), f"{source}[mom]", timeout=240)
    return env


def launch(entry, format_id, success_status, blocked_status, run_prefix, pending_gates, *, launcher_source=None, entry_args=(), completed_failure_gate=None, completed_decision_key=None):
    recovered = os.getenv("SDK_CLOSURE_RECOVERED_RESULTS")
    name = Path(recovered).name if recovered else run_prefix + "-" + uuid4().hex[:12]
    if not re.fullmatch(re.escape(run_prefix) + r"-[0-9a-f]{12}", name):
        raise ValueError("Invalid run ID")
    out = Path(recovered) if recovered else Path("/kaggle/working") / name
    decision_path = out / "decision.json"
    with tempfile.TemporaryDirectory(prefix="minicells-sdk-closure-") as temp:
        scratch = Path(temp)
        source = launcher_source if launcher_source is not None else scratch / "source"
        if launcher_source is None:
            run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                "--branch", BRANCH, REPO, str(source), timeout=180)
        run("git", "sparse-checkout", "set", EXPERIMENT, RESEARCH + "/minicells-next-stage",
            "apps/mom-native-cells", "src", "scripts/research", cwd=source, timeout=180)
        commit = run("git", "rev-parse", "HEAD", cwd=source, capture_output=True, text=True).stdout.strip()
        sys.path.insert(0, str(source))
        from scripts.research.publish_experiment_results import (
            ExperimentSpec, load_github_token, prepare_artifacts, push_results,
        )
        load_github_token("GITHUB_TOKEN")
        if recovered:
            decision = json.loads(decision_path.read_text())
            if decision.get("source_commit") != commit or decision.get("format") != format_id:
                raise ValueError("Recovered output must match its frozen source commit")
        else:
            reason = None
            try:
                env = install_runtime(source, scratch, commit)
                (scratch / "work").mkdir()
                run(sys.executable, "-I", str(source / EXPERIMENT / entry),
                    str(out), str(scratch / "work"), *entry_args, env=env, timeout=3600)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                reason = f"{type(exc).__name__}: {exc}"
            out.mkdir(parents=True, exist_ok=True)
            decision = (json.loads(decision_path.read_text()) if decision_path.exists() else
                        dict(format=format_id, status=blocked_status, scientific_status="DEVELOPMENT_ONLY",
                             diagnosis=reason, source_commit=commit,
                             gates=pending_gates))
            decision.update(script_version_id=os.getenv("KAGGLE_SCRIPT_VERSION_ID"))
            decision_path.write_text(json.dumps(decision, indent=2))
        relative = "results/" + name
        shutil.copytree(out, source / relative, ignore=shutil.ignore_patterns("*.zip"))
        artifact, branch = "artifacts/experiments/" + name, "kaggle/" + name
        run("git", "sparse-checkout", "add", artifact, cwd=source, timeout=120)
        files = tuple(sorted(path.name for path in (source / relative).iterdir() if path.is_file()))
        spec = ExperimentSpec(relative, artifact, files, branch, format_id)
        published = prepare_artifacts(source, name, spec, decision.get("script_version_id"))
        push_results(source, published, name, branch, "GITHUB_TOKEN", "origin/main")
        print(f"{entry}: {decision['status']} {branch}", flush=True)
        completed_failure = (completed_failure_gate is not None
                             and decision.get("gates", {}).get(completed_failure_gate) == "FAIL")
        completed_diagnostic = (completed_decision_key is not None
                                and decision.get(completed_decision_key) is True)
        if decision["status"] != success_status and not (completed_failure or completed_diagnostic):
            raise RuntimeError("SDK closure gate did not pass. See published decision.")


def main():
    launch("gate_a.py", FORMAT, "INTEGRATION_PASS", "BLOCKED_INTEGRATION",
           "minicells-sdk-integration-closure",
           dict(A="INCOMPLETE", B="WAIT_GATE_A", C="WAIT_GATE_B", D="WAIT_GATE_C"))


if __name__ == "__main__":
    main()
