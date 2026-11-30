"""Recover only the NNM001 evidence from Kaggle Version 457 and publish it on CPU."""
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import requests

VERSION_LABEL = "v457"
ORIGINAL_SCRIPT_VERSION = "375815375"
ORIGINAL_SOURCE = "d884f0dcfffcc8cf631a3b0d26ddd94bc9301dcb"
REPAIR_SOURCE = "9f1c4fadf9bc9f3da6785f1a0fa5b446e03cada9"
REPAIR_SHA256 = "7cafe4ee1ff7d3305a9603720d370dc7e24c9b0fffd977e9c47ab48661c29a7d"
ROOT = "research/projects/continual-learning/experiments/minicells-next-stage"
NAME = "minicells-native-natural-memory-001"
API = "https://api.kaggle.com/v1/kernels.KernelsApiService/ListKernelSessionOutput"
FILES = {
    "decision.json", "result.json", "report.md", "manifest.json", "environment.json",
    "restore_reference.json", "restore_result.json", "ar002_shared_parity.json",
    "fixture_manifest.json", "training_fixture.json", "development_fixture.json",
    "training_rows.jsonl", "development_rows.jsonl", "development_policy.json",
    "metrics.json", "cpu-tests.log", "preparation.log", "execution.log",
}
MAX_FILE_BYTES = 16 * 1024 * 1024


def token():
    value = os.getenv("KAGGLE_API_TOKEN", "").strip()
    if not value:
        try:
            from kaggle_secrets import UserSecretsClient

            value = UserSecretsClient().get_secret("KAGGLE_API_TOKEN").strip()
        except Exception:
            raise SystemExit("Enable the KAGGLE_API_TOKEN Secret for this CPU recovery run.") from None
    if not value:
        raise SystemExit("The Kaggle API token was empty.")
    return value


def listed_folders(secret):
    result = {}
    page_token = ""
    seen = set()
    while page_token not in seen:
        seen.add(page_token)
        payload = dict(userName="bingjiangli", kernelSlug="minicells", versionLabel=VERSION_LABEL, pageSize=200)
        if page_token:
            payload["pageToken"] = page_token
        response = requests.post(API, json=payload, headers={"Authorization": f"Bearer {secret}"},
                                 timeout=25, allow_redirects=False)
        if response.status_code != 200:
            raise RuntimeError(f"Kaggle output listing returned HTTP {response.status_code} for {VERSION_LABEL}")
        page = response.json()
        for entry in page.get("files", []):
            parts = PurePosixPath(entry.get("fileName", "")).parts
            if (len(parts) == 2 and re.fullmatch(rf"{NAME}-[0-9a-f]{{12}}", parts[0])
                    and parts[1] in FILES and entry.get("url")):
                result.setdefault(parts[0], {})[parts[1]] = entry["url"]
        page_token = page.get("nextPageToken", "")
        if not page_token:
            return result
    raise RuntimeError("Kaggle returned a repeated output page token")


def read_file(url, name):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise RuntimeError(f"Unexpected HTTPS download URL for {name}")
    try:
        # The API credential stays on Kaggle's listing endpoint.
        with requests.get(url, stream=True, timeout=(10, 30)) as response:
            if response.status_code != 200:
                raise RuntimeError(f"Output download returned HTTP {response.status_code} for {name}")
            data = bytearray()
            for chunk in response.iter_content(65536):
                data.extend(chunk)
                if len(data) > MAX_FILE_BYTES:
                    raise RuntimeError(f"Refusing to download an oversized evidence file: {name}")
            return bytes(data)
    except requests.RequestException as exc:
        raise RuntimeError(f"Output download failed for {name}: {type(exc).__name__}") from None


def recover(root, folders):
    eligible = []
    for folder, files in folders.items():
        if "manifest.json" not in files:
            continue
        content = read_file(files["manifest.json"], "manifest.json")
        manifest = json.loads(content)
        identity = manifest.get("source_commit"), manifest.get("script_version_id")
        if identity == (ORIGINAL_SOURCE, ORIGINAL_SCRIPT_VERSION):
            eligible.append((folder, files, content, manifest["artifacts_sha256"]))
    if len(eligible) != 1:
        raise RuntimeError(f"Expected one manifest for scriptVersionId={ORIGINAL_SCRIPT_VERSION}, got {len(eligible)}")
    folder, files, manifest, hashes = eligible[0]
    missing = FILES - files.keys()
    if missing:
        raise RuntimeError(f"Saved Kaggle output is missing {', '.join(sorted(missing))}")
    out = root / folder
    out.mkdir(parents=True, exist_ok=False)
    for name in sorted(FILES - {"manifest.json"}):
        content = read_file(files[name], name)
        if sha256(content).hexdigest() != hashes.get(name):
            raise RuntimeError(f"Saved manifest hash mismatch for {name}")
        (out / name).write_bytes(content)
    (out / "manifest.json").write_bytes(manifest)
    return out


def main():
    root = Path("/kaggle/working/nnm001-recovered")
    print(f"NNM001_RECOVERY_START version={VERSION_LABEL} scriptVersionId={ORIGINAL_SCRIPT_VERSION}", flush=True)
    try:
        folders = listed_folders(token())
    except requests.RequestException as exc:
        raise SystemExit(f"Kaggle output listing failed: {type(exc).__name__}") from None
    out = recover(root, folders)
    print(f"NNM001_RECOVERY_VERIFIED files={len(FILES)} output={out}", flush=True)
    decision = json.loads((out / "decision.json").read_bytes())
    print("NNM001_SAVED_DECISION", json.dumps({key: decision.get(key) for key in (
        "status", "engineering_status", "holdout_status", "development_gates", "chosen_on_training")}), flush=True)
    with TemporaryDirectory(prefix="nnm001-cpu-recovery-") as tmp:
        script = Path(tmp) / "kaggle_native_natural_memory.py"
        url = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{REPAIR_SOURCE}/{ROOT}/{script.name}"
        content = read_file(url, script.name)
        if sha256(content).hexdigest() != REPAIR_SHA256:
            raise RuntimeError("The publisher differs from the pinned SHA-256")
        script.write_bytes(content)
        completed = subprocess.run([sys.executable, "-u", str(script), "--publish-only", str(out),
                                    "--source-commit", ORIGINAL_SOURCE, "--script-version-id",
                                    ORIGINAL_SCRIPT_VERSION], check=False)
        if completed.returncode:
            print("NNM001_RECOVERY_PUBLICATION_PENDING: verified files remain in nnm001-recovered.", flush=True)


if __name__ == "__main__":
    main()
