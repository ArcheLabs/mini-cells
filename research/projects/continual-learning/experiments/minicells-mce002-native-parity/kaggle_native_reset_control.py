"""Kaggle launcher for MCE-002A Native Reset Control."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

REPO = "https://github.com/ArcheLabs/mini-cells.git"
BRANCH = "codex/mce002-native-reset-control"
RESEARCH = "research/projects/continual-learning/experiments"
EXPERIMENT = f"{RESEARCH}/minicells-mce002-native-parity"
FAST = f"{RESEARCH}/minicells-mce002-fast"
CLOSURE = f"{RESEARCH}/minicells-sdk-integration-closure"
PREFIX = "minicells-mce002-native-reset-control"


def git(source, *args):
    return subprocess.check_output(("git", *args), cwd=source, text=True, timeout=120).strip()


def main():
    started = monotonic()
    recovery = os.getenv("MCE002_RESET_RECOVERY")
    out = (Path(recovery) if recovery else
           Path("/kaggle/working") / f"{PREFIX}-{uuid4().hex[:12]}")
    if not re.fullmatch(f"{PREFIX}-[0-9a-f]{{12}}", out.name):
        raise ValueError("Invalid parity output directory name")

    with TemporaryDirectory(prefix="mce002-parity-") as temp:
        scratch = Path(temp)
        source = scratch / "source"
        git(scratch, "clone", "--depth=1", "--filter=blob:none", "--sparse", "--branch",
            BRANCH, REPO, str(source))
        target = (json.loads((out / "decision.json").read_bytes())["source_commit"] if recovery
                  else os.getenv("MCE002_RESET_SOURCE"))
        if target and git(source, "rev-parse", "HEAD") != target:
            if not re.fullmatch(r"[0-9a-f]{40}", target):
                raise ValueError("Invalid source commit")
            git(source, "fetch", "--depth=1", "--filter=blob:none", "origin", target)
        git(source, "sparse-checkout", "set", EXPERIMENT, FAST, CLOSURE, "src",
            "apps/mom-native-cells", "scripts/research")
        git(source, "checkout", "--detach", target or "HEAD")
        commit = git(source, "rev-parse", "HEAD")
        sys.path[:0] = [str(source / p) for p in (EXPERIMENT, FAST, CLOSURE)] + [str(source)]
        from kaggle_gate_a import install_runtime
        from kaggle_mce002_fast import devices, package, remaining, verify_sdk
        from native_reset_control import CELL_HASH_STATUS, FORMAT, PARITY_COMMIT, SDK_COMMIT, collect, historical, write_json
        from mce002_fast import download_fixture
        from mce002_fast import digest
        from scripts.research.publish_experiment_results import (
            ExperimentSpec, load_github_token, prepare_artifacts, push_results,
        )

        load_github_token("GITHUB_TOKEN")
        if not recovery:
            out.mkdir(parents=True)
            error = None
            try:
                verify_sdk(source, SDK_COMMIT)
                download_fixture(out)
                historical(out)
                uuids = devices()
                env = install_runtime(source, scratch, commit)

                def run(item):
                    shard, gpu = item
                    subprocess.run((sys.executable, "-I", str(source / EXPERIMENT / "native_reset_control.py"),
                                    str(out), str(scratch / f"registry-{shard}"), str(shard)),
                                   env={**env, "CUDA_VISIBLE_DEVICES": gpu}, check=True,
                                   timeout=remaining(started + 825))

                with ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(run, enumerate(uuids)))
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                error = str(exc)
            complete, count, finish = collect(out)
            measured = complete and error is None
            write_json(out / "decision.json", dict(format=FORMAT,
                       status="MEASURED_PENDING_REVIEW" if measured else "INCOMPLETE",
                       engineering_status="PASS" if measured else "FAIL",
                       diagnosis=error or ("Native Reset measured for all 16 frozen questions. Semantic review is pending."
                                           if measured else "The 16-question Native Reset result is incomplete."),
                       scientific_status="DEVELOPMENT_ONLY", experiment="MCE-002A Native Reset Control",
                       source_commit=commit, sdk_commit=SDK_COMMIT, baseline_artifact_commit=PARITY_COMMIT,
                       script_version_id=os.getenv("KAGGLE_SCRIPT_VERSION_ID"), generations=count, finish_reasons=finish,
                       cell_recurrent_comparison=CELL_HASH_STATUS,
                       elapsed_seconds=round(monotonic() - started, 3),
                       case_records_sha256=digest(out / "case-records.jsonl"), scientific_diagnosis="INCONCLUSIVE", quality_review="PENDING",
                       release_decision_effect="NONE"))
            package(out)
        decision = json.loads((out / "decision.json").read_bytes())
        if (decision["source_commit"] != commit or decision["format"] != FORMAT
                or digest(out / "case-records.jsonl") != decision["case_records_sha256"]):
            raise ValueError("Kaggle output does not match the frozen source or record digest")
        relative = f"results/{out.name}"
        artifact = f"artifacts/experiments/{PREFIX}/{out.name.removeprefix(PREFIX + '-')}"
        branch = f"kaggle/{out.name}"
        git(source, "sparse-checkout", "add", artifact)
        shutil.copytree(out, source / relative, ignore=shutil.ignore_patterns("*.zip", "*.tmp"))
        files = tuple(sorted(p.relative_to(out).as_posix() for p in out.rglob("*")
                             if p.is_file() and p.suffix not in (".zip", ".tmp") and not p.name.startswith("case-mce001")
                             and p.relative_to(out).parts[0] != "reference"))
        spec = ExperimentSpec(relative, artifact, files, branch, FORMAT)
        result = prepare_artifacts(source, out.name, spec, decision["script_version_id"])
        push_results(source, result, out.name, branch, "GITHUB_TOKEN", "origin/main")
        print(f"NATIVE_RESET_PUBLISHED {branch} {decision['status']}", flush=True)


if __name__ == "__main__":
    main()
