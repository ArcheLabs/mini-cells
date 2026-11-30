"""Run frozen NAG003 shards on Kaggle and publish the single verified aggregate."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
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
    APP, ROOT, checked_source, digest, git_output, run, run_and_log, t4_properties, write,
)

NAME = "minicells-natural-answer-generalization-003"
FORMAT = "minicells.natural-answer-generalization-003.v1"
MODULE = "natural_answer_generalization_003.py"
HISTORY = "8e9d54663be2a0ce7793677accf17971ee38ddec"
SHARDS = 8
SESSION_SECONDS = 8 * 3600
SPLITS = ("historical_replay", "independent_holdout")
ROWS = (*[f"results/{s}_rows.jsonl" for s in SPLITS], "results/restart_probe_rows.jsonl")
FIXTURES = ("dataset_manifest.json", "generation_protocol.json",
            *[f"panels/{s}.jsonl" for s in SPLITS])
EVIDENCE = (*ROWS, *FIXTURES, "tokenizer_preflight.json", "source_comparison.json", "environment.json")
FILES = (*EVIDENCE, "metrics.json", "decision.json", "result.json", "report.md", "execution.log",
         "dependencies.log", "cpu-tests.log", "shard_receipts.json", "manifest.json")


def completed_refs(repo, stem):
    output = git_output(repo, "ls-remote", "--heads", "origin", f"refs/heads/kaggle/{stem}-*")
    completed = {}
    final = None
    for line in output.splitlines():
        sha, ref = line.split("\t")
        name = ref.removeprefix(f"refs/heads/kaggle/{stem}-")
        match = re.fullmatch(r"(s[0-7]|final)-([0-9a-f]{12})", name)
        if match is None:
            continue
        if match[1] == "final":
            if final is not None:
                raise RuntimeError("Multiple aggregate publications exist for the same frozen protocol")
            final = (sha, ref, stem + "-" + name)
        else:
            index = int(match[1][1])
            if index in completed:
                raise RuntimeError(f"Multiple frozen publications exist for shard {index}")
            completed[index] = (sha, ref, stem + "-" + name)
    return completed, final


def publish(repo, out, label, identity):
    from scripts.research.publish_experiment_results import ExperimentSpec, prepare_artifacts, push_results
    from kaggle_natural_answer_generalization import verified_publication

    relative = f"results/{label}"
    artifact = f"artifacts/experiments/{NAME}/{label.removeprefix(NAME + '-')}"
    branch = f"kaggle/{label}"
    files = [name for name in FILES if name != "manifest.json" and (out / name).is_file()]
    hashes = {name: digest(out / name) for name in files}
    write(out / "manifest.json", dict(artifacts_sha256=hashes, source_commit=identity["source_commit"],
                                      script_version_id=identity["script_version_id"], publication_branch=branch))
    with ZipFile(out / "publication-recovery.zip", "w", compression=ZIP_DEFLATED) as zipfile:
        for name in [*files, "manifest.json"]:
            zipfile.write(out / name, f"{label}/{name}")
    run("git", "checkout", "--detach", identity["source_commit"], cwd=repo, timeout=180)
    run("git", "sparse-checkout", "add", artifact, cwd=repo, timeout=180)
    for name in [*files, "manifest.json"]:
        dest = repo / relative / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out / name, dest)
    spec = ExperimentSpec(relative, artifact, tuple([*files, "manifest.json"]), branch, FORMAT)
    bundle = prepare_artifacts(repo, label, spec, identity["script_version_id"])
    try:
        try:
            push_results(repo, bundle, label, branch, "GITHUB_TOKEN", "origin/main")
        except (OSError, RuntimeError, subprocess.SubprocessError):
            push_results(repo, bundle, label, branch, "GITHUB_TOKEN", "origin/main")
        commit = git_output(repo, "rev-parse", "HEAD").strip()
        verified_publication(repo, branch, commit, artifact, hashes, digest(out / "manifest.json"))
    finally:
        run("git", "checkout", "--detach", identity["source_commit"], cwd=repo, timeout=180)
    receipt = dict(branch=branch, commit=commit, verified_files=len(hashes) + 1,
                   manifest_sha256=digest(out / "manifest.json"))
    write(out / "publication_receipt.json", receipt)
    print("NAG003_PUBLISHED", json.dumps(receipt), flush=True)


def recover_shard(repo, source, index, record):
    expected, ref, label = record
    run("git", "fetch", "--depth=1", "origin", ref, cwd=repo, timeout=180)
    if git_output(repo, "rev-parse", "FETCH_HEAD").strip() != expected:
        raise RuntimeError("Shard branch moved while assembling evidence")
    folder = f"artifacts/experiments/{NAME}/{label.removeprefix(NAME + '-')}"

    def read(name):
        return git_output(repo, "show", f"{expected}:{folder}/{name}", text=False)

    manifest = read("manifest.json")
    identity = json.loads(manifest)
    if identity["source_commit"] != source or identity["publication_branch"] != ref.removeprefix("refs/heads/"):
        raise RuntimeError("Shard publication has a different frozen identity")
    data = {name: read(name) for name in (*EVIDENCE, "decision.json")}
    for name, raw in data.items():
        if sha256(raw).hexdigest() != identity["artifacts_sha256"][name]:
            raise RuntimeError(f"Archived shard {index} differs for {name}")
    decision = json.loads(data["decision.json"])
    if (decision["shard"] != index or decision["status"] != "SHARD_COMPLETE"
            or decision["source_commit"] != source):
        raise RuntimeError("Shard decision differs from the frozen run")
    receipt = dict(index=index, commit=expected, branch=identity["publication_branch"],
                   manifest_sha256=sha256(manifest).hexdigest(), run=decision)
    return data, receipt


def collect(repo, out, source, completed):
    from natural_answer_generalization_003_fixture import FIXTURES as FROZEN, load_frozen

    panels, expected = load_frozen()
    receipts = []
    envs = {}
    source_info = None
    results = {name: [] for name in ROWS}
    preflight = {}
    for index, record in sorted(completed.items()):
        data, receipt = recover_shard(repo, source, index, record)
        receipts.append(receipt)
        envs[str(index)] = json.loads(data["environment.json"])
        for name in FIXTURES:
            if index == 0:
                dest = out / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data[name])
            elif data[name] != (out / name).read_bytes():
                raise ValueError(f"Artifact differs across shards for {name}")
        this_source = json.loads(data["source_comparison.json"])
        if index and source_info != this_source:
            raise ValueError("Source comparison differs across shards")
        source_info = this_source
        for name in ROWS:
            batch = [json.loads(line) for line in data[name].splitlines()]
            if name == ROWS[2]:
                selected = [case for case in panels[SPLITS[1]][index::SHARDS]
                            if case["id"] in expected["restart_ids"]]
            else:
                selected = panels[SPLITS[ROWS.index(name)]][index::SHARDS]
            if [r["id"] for r in batch] != [r["id"] for r in selected]:
                raise RuntimeError(f"Shard row mismatch for index {index} and {name}")
            if name != ROWS[2] and any(any(row[k] != case[k] for k in case)
                                       for row, case in zip(batch, selected, strict=True)):
                raise RuntimeError(f"Frozen case changed in shard {index}")
            results[name].extend(batch)
        shard_inputs = json.loads(data["tokenizer_preflight.json"])
        if index == 0:
            preflight = shard_inputs
        elif preflight != shard_inputs:
            raise RuntimeError("Tokenizer preflight differs across shards")
    if any((out / "panels" / f"{name}.jsonl").read_bytes() != (FROZEN / f"{name}.jsonl").read_bytes()
           for name in SPLITS):
        raise RuntimeError("Joined panels differ from frozen fixture bytes")
    for name, rows in results.items():
        order = {row["id"]: i for i, row in enumerate(panels[SPLITS[0] if name == ROWS[0] else SPLITS[1]])}
        rows.sort(key=lambda row: order[row["id"]])
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    if json.loads((out / "dataset_manifest.json").read_bytes()) != json.loads(json.dumps(expected)):
        raise RuntimeError("Joined manifest differs from frozen dataset identity")
    write(out / "environment.json", envs)
    write(out / "source_comparison.json", source_info)
    write(out / "tokenizer_preflight.json", preflight)
    write(out / "shard_receipts.json", receipts)


def execute(*, repo, out, label, identity, source_dir, phase_args, timeout, env=None):
    provenance = out / ".provenance.json"
    write(provenance, identity)
    action_error = None
    try:
        run_and_log([sys.executable, "-u", str(source_dir / MODULE), str(out),
                     "--repo", str(repo), "--provenance", str(provenance), *phase_args],
                    out / "execution.log", cwd=repo, env=env or os.environ.copy(), timeout=timeout)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        action_error = exc
    receipt = out / "decision.json"
    if action_error or not receipt.is_file():
        decision = dict(identity, format=FORMAT, experiment=NAME.upper(), status="INCONCLUSIVE",
                        engineering_status="FAIL", scientific_status="NOT_EVALUATED",
                        diagnosis=str(action_error or "No decision produced"))
        write(receipt, decision)
        write(out / "result.json", decision)
        if not (out / "report.md").is_file():
            (out / "report.md").write_text(f"# {NAME.upper()}\n\n{decision['diagnosis']}\n", encoding="utf-8")
        publish(repo, out, label + "-failed", identity)
        raise RuntimeError("NAG003 archived the failed attempt") from action_error
    publish(repo, out, label, identity)


def main(argv=None, *, work=Path("/kaggle/working")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    options = parser.parse_args(argv)
    source = options.source_commit
    if re.fullmatch(r"[0-9a-f]{40}", source) is None:
        parser.error("Expected a 40-character source commit")
    started = time.monotonic()
    stem = f"{NAME}-{source[:12]}"
    script_id = os.getenv("KAGGLE_SCRIPT_VERSION_ID") or None
    if script_id is not None and not script_id.isdecimal():
        raise ValueError("Invalid Kaggle script version metadata")
    session = work / (stem + "-session-" + uuid4().hex[:12])
    session.mkdir()
    identity = dict(source_commit=source, script_version_id=script_id,
                    version_origin="kaggle_environment" if script_id else "frozen_source_and_run_id",
                    session_id=session.name)
    with TemporaryDirectory(prefix="nag003-kaggle-") as directory:
        temp = Path(directory)
        repo = temp / "source"
        identity["git_tree"] = checked_source(repo, source)
        source_dir = repo / ROOT
        for filename in (Path(__file__).name, "kaggle_natural_answer_generalization.py"):
            if digest(Path(__file__).with_name(filename)) != digest(source_dir / filename):
                raise RuntimeError("Launcher differs from frozen source")
        sys.path[:0] = [str(repo), str(source_dir)]
        from scripts.research.publish_experiment_results import load_github_token

        load_github_token("GITHUB_TOKEN")
        completed, final = completed_refs(repo, stem)
        if final is not None:
            print(f"NAG003_ALREADY_PUBLISHED {final[1]} {final[0]}", flush=True)
            return
        identity["launcher_sha256"] = digest(Path(__file__))
        identity["protocol_sha256"] = digest(source_dir / "NATURAL-ANSWER-GENERALIZATION-003.md")
        identity["dataset_manifest_sha256"] = digest(source_dir / "nag003-fixtures/dataset_manifest.json")
        identity["experiment_script_sha256"] = digest(source_dir / MODULE)
        if len(completed) < SHARDS:
            identity.update(t4_properties())
            run("git", "fetch", "--filter=blob:none", "--depth=1", "origin", HISTORY, cwd=repo, timeout=180)
        constraints = temp / "constraints.txt"
        constraints.write_text(f"torch=={version('torch')}\ntriton=={version('triton')}\n", encoding="utf-8")
        dep_log = session / "dependencies.log"
        run_and_log([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                     str(repo / APP), "--wheel-dir", str(temp)], dep_log,
                    env=os.environ.copy(), cwd=temp, timeout=180)
        wheel, = temp.glob("minicells_native_sdk-0.1.0-*.whl")
        identity["wheel_sha256"] = digest(wheel)
        run(sys.executable, "-m", "pip", "install", "-c", str(constraints), str(wheel), timeout=300)
        run_and_log([sys.executable, "-m", "unittest", "discover", "-s", str(source_dir), "-p", "test_*.py"],
                    session / "cpu-tests.log", cwd=temp,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=300)
        durations = []
        for index in range(SHARDS):
            if index in completed:
                continue
            remaining = SESSION_SECONDS - (time.monotonic() - started)
            if durations and remaining < 1.35 * max(durations) + 1800:
                break
            shard_started = time.monotonic()
            label = f"{stem}-s{index}-{uuid4().hex[:12]}"
            out = session / label
            out.mkdir()
            for name in ("cpu-tests.log", "dependencies.log"):
                shutil.copy2(session / name, out / name)
            print(f"NAG003_SHARD_START index={index} total={SHARDS} run={label}", flush=True)
            execute(repo=repo, out=out, label=label, identity=identity, source_dir=source_dir,
                    phase_args=["--shard", str(index)], timeout=remaining - 600,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": identity["gpu_uuid"]})
            completed, _ = completed_refs(repo, stem)
            if index not in completed:
                raise RuntimeError("Published shard could not be rediscovered")
            durations.append(time.monotonic() - shard_started)
        if len(completed) < SHARDS:
            print(f"NAG003_RESUME_REQUIRED completed={len(completed)}/{SHARDS}. Save & Run the same entry again.", flush=True)
            return
        final_label = f"{stem}-final-{uuid4().hex[:12]}"
        final_out = session / final_label
        final_out.mkdir()
        for name in ("cpu-tests.log", "dependencies.log"):
            shutil.copy2(session / name, final_out / name)
        collect(repo, final_out, source, completed)
        execute(repo=repo, out=final_out, label=final_label, identity=identity, source_dir=source_dir,
                phase_args=["--aggregate-only"], timeout=1200)
        print("NAG003_COMPLETE", json.loads((final_out / "decision.json").read_bytes())["status"], flush=True)


if __name__ == "__main__":
    main()
