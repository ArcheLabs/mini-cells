"""Publish NNM001 Version 457 evidence using the A3.1 versioned Output path."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

KAGGLE_REF = "bingjiangli/minicells/457"
KAGGLE_DOWNLOAD_VERSION = "2.2.5"
ORIGINAL_SCRIPT_VERSION = "375815375"
ORIGINAL_SOURCE = "d884f0dcfffcc8cf631a3b0d26ddd94bc9301dcb"
REPAIR_SOURCE = "9f1c4fadf9bc9f3da6785f1a0fa5b446e03cada9"
REPAIR_SHA256 = "7cafe4ee1ff7d3305a9603720d370dc7e24c9b0fffd977e9c47ab48661c29a7d"
ROOT = "research/projects/continual-learning/experiments/minicells-next-stage"
NAME = "minicells-native-natural-memory-001"
FILES = {
    "decision.json", "result.json", "report.md", "manifest.json", "environment.json",
    "restore_reference.json", "restore_result.json", "ar002_shared_parity.json",
    "fixture_manifest.json", "training_fixture.json", "development_fixture.json",
    "training_rows.jsonl", "development_rows.jsonl", "development_policy.json",
    "metrics.json", "cpu-tests.log", "preparation.log", "execution.log",
}
MAX_FILE_BYTES = 16 * 1024 * 1024


def small_file(path):
    if path.stat().st_size > MAX_FILE_BYTES:
        raise RuntimeError(f"Refusing oversized evidence file: {path.name}")
    return path.read_bytes()


def source_folder(input_root, *, required=True):
    matches = []
    for path in input_root.rglob("manifest.json"):
        if re.fullmatch(rf"{NAME}-[0-9a-f]{{12}}", path.parent.name) is None:
            continue
        manifest = json.loads(small_file(path))
        identity = manifest.get("source_commit"), manifest.get("script_version_id")
        if identity == (ORIGINAL_SOURCE, ORIGINAL_SCRIPT_VERSION):
            matches.append((path.parent, manifest["artifacts_sha256"]))
    if not matches and not required:
        return None
    if len(matches) != 1:
        raise RuntimeError(f"Expected one Version 457 manifest for {ORIGINAL_SCRIPT_VERSION}; found {len(matches)}.")
    return matches[0]


def recover(root, input_root):
    source, hashes = source_folder(input_root)
    missing = {name for name in FILES if not (source / name).is_file()}
    if missing:
        raise RuntimeError(f"Saved Kaggle output is missing {', '.join(sorted(missing))}")
    contents = {}
    for name in sorted(FILES):
        content = small_file(source / name)
        if name != "manifest.json" and sha256(content).hexdigest() != hashes.get(name):
            raise RuntimeError(f"Saved manifest hash mismatch for {name}")
        contents[name] = content
    out = root / source.name
    out.mkdir(parents=True, exist_ok=False)
    with ZipFile(root / "nnm001-v457-evidence.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            (out / name).write_bytes(data)
            archive.writestr(f"{source.name}/{name}", data)
    return out


def download_token():
    value = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if not value:
        try:
            from kaggle_secrets import UserSecretsClient

            value = UserSecretsClient().get_secret("KAGGLE_API_TOKEN").strip()
        except Exception:
            raise RuntimeError("Attach the KAGGLE_API_TOKEN Secret for versioned Output download.") from None
    if not value:
        raise RuntimeError("The KAGGLE_API_TOKEN Secret is empty.")
    return value


def download_historical_output(work):
    """Follow m1_l2norm_isolation.download_historical_output with this run's file filter."""
    token = download_token()
    target = work / "historical-output"
    target.mkdir()
    package = work / "kaggle-download-cli"
    env = {key: value for key, value in os.environ.items()
           if key not in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "GITHUB_TOKEN", "HF_TOKEN")}
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--quiet",
                        "--target", str(package), f"kaggle=={KAGGLE_DOWNLOAD_VERSION}", "six==1.17.0"],
                       env=env, check=True, timeout=120, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not prepare the established Kaggle CLI: {type(exc).__name__}.") from None
    download_env = dict(env, KAGGLE_API_TOKEN=token, PYTHONPATH=str(package))
    allowlist = "|".join(re.escape(name) for name in sorted(FILES))
    file_pattern = rf"(?:^|/){NAME}-[0-9a-f]{{12}}/(?:{allowlist})$"
    command = [sys.executable, "-c", "from kaggle.cli import main; main()", "kernels", "output", KAGGLE_REF,
               "--file-pattern", file_pattern, "-q", "-p", str(target)]
    try:
        subprocess.run(command, env=download_env, check=True, timeout=240, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        match = re.search(r"\b(401|403|404|429)\b", str(exc.stderr))
        status = f"HTTP {match.group(1)}" if match else f"exit {exc.returncode}"
        raise RuntimeError(f"Versioned Kaggle CLI output download failed ({status}).") from None
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Versioned Kaggle CLI output download failed: {type(exc).__name__}.") from None
    return target


def main():
    root = Path("/kaggle/working/nnm001-recovered")
    print(f"NNM001_RECOVERY_START kaggle_ref={KAGGLE_REF} scriptVersionId={ORIGINAL_SCRIPT_VERSION}", flush=True)
    mounted = Path("/kaggle/input")
    if source_folder(mounted, required=False) is not None:
        out = recover(root, mounted)
    else:
        print("NNM001_RECOVERY_TRANSPORT=A3_VERSIONED_KAGGLE_CLI", flush=True)
        with TemporaryDirectory(prefix="nnm001-versioned-output-") as temp:
            fetched = download_historical_output(Path(temp))
            out = recover(root, fetched)
    print(f"NNM001_RECOVERY_VERIFIED files={len(FILES)} output={out}", flush=True)
    decision = json.loads((out / "decision.json").read_bytes())
    print("NNM001_SAVED_DECISION", json.dumps({key: decision.get(key) for key in (
        "status", "engineering_status", "holdout_status", "development_gates", "chosen_on_training")}), flush=True)
    with TemporaryDirectory(prefix="nnm001-cpu-recovery-") as tmp:
        script = Path(tmp) / "kaggle_native_natural_memory.py"
        url = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{REPAIR_SOURCE}/{ROOT}/{script.name}"
        with urlopen(url, timeout=45) as response:
            content = response.read(MAX_FILE_BYTES + 1)
        if sha256(content).hexdigest() != REPAIR_SHA256:
            raise RuntimeError("The publisher differs from the pinned SHA-256")
        script.write_bytes(content)
        completed = subprocess.run([sys.executable, "-u", str(script), "--publish-only", str(out),
                                    "--source-commit", ORIGINAL_SOURCE, "--script-version-id",
                                    ORIGINAL_SCRIPT_VERSION], check=False)
        if completed.returncode:
            print("NNM001_RECOVERY_PUBLICATION_PENDING: download nnm001-recovered/nnm001-v457-evidence.zip.", flush=True)


if __name__ == "__main__":
    main()
