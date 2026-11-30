"""Publish NNM001 Version 457 evidence from an explicitly mounted Kaggle input."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

VERSION_LABEL = "v457"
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


def source_folder(input_root):
    matches = []
    for path in input_root.rglob("manifest.json"):
        if re.fullmatch(rf"{NAME}-[0-9a-f]{{12}}", path.parent.name) is None:
            continue
        manifest = json.loads(small_file(path))
        identity = manifest.get("source_commit"), manifest.get("script_version_id")
        if identity == (ORIGINAL_SOURCE, ORIGINAL_SCRIPT_VERSION):
            matches.append((path.parent, manifest["artifacts_sha256"]))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one mounted Version 457 manifest for {ORIGINAL_SCRIPT_VERSION}; "
                           f"found {len(matches)}. Attach the exact Version 457 output as Kaggle Input.")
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


def main():
    root = Path("/kaggle/working/nnm001-recovered")
    print(f"NNM001_RECOVERY_START version={VERSION_LABEL} scriptVersionId={ORIGINAL_SCRIPT_VERSION}", flush=True)
    out = recover(root, Path("/kaggle/input"))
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
