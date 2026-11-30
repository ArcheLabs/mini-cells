"""Paste this entry into the Kaggle editor, then Save & Run All on T4."""
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen
from uuid import uuid4

SOURCE_COMMIT = "ba3a667ea283098875fafbe9950ef715b68f66aa"
SOURCE_PATH = "research/projects/continual-learning/experiments/minicells-next-stage"
LAUNCHER_NAME = "kaggle_natural_answer_generalization.py"
LAUNCHER_SHA256 = "2afcab5cef1de4b2a8e79c6e455678db2290143925874a74d71b32e4d108dd4a"
REMOTE = "https://github.com/ArcheLabs/mini-cells.git"
HANDOFF = "refs/heads/kaggle-version-handoff/nag002"
WAIT_SECONDS = 1200


def version_from_refs(stdout, nonce):
    prefix = f"{HANDOFF}/{nonce}/"
    versions = set()
    for line in stdout.splitlines():
        commit, sep, ref = line.partition("\t")
        if not sep or not ref.startswith(prefix):
            continue
        version = ref.removeprefix(prefix)
        if (commit != SOURCE_COMMIT or re.fullmatch(r"[1-9][0-9]{7,}", version) is None):
            raise RuntimeError("Invalid version handoff for this run. No GPU evaluation started.")
        versions.add(version)
    if len(versions) > 1:
        raise RuntimeError("Conflicting version handoffs. No GPU evaluation started.")
    return next(iter(versions), None)


def await_version(nonce, *, timeout=WAIT_SECONDS, poll_seconds=12):
    deadline = time.monotonic() + timeout
    print(f"NAG002_WAITING_VERSION marker={nonce} timeout_seconds={timeout}", flush=True)
    print("Keep this run open. Send the marker above and this run's Kaggle log URL with scriptVersionId.", flush=True)
    pattern = f"{HANDOFF}/{nonce}/*"
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            result = subprocess.run(
                ["git", "ls-remote", "--heads", REMOTE, pattern],
                capture_output=True, text=True, check=True, timeout=min(remaining, 15),
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            result = None
        if result is not None:
            version = version_from_refs(result.stdout, nonce)
            if version is not None:
                print(f"NAG002_KAGGLE_VERSION_VERIFIED marker={nonce} scriptVersionId={version}", flush=True)
                return version
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(poll_seconds, remaining))
    raise SystemExit("Timed out waiting for this execution's version handoff. No GPU evaluation started.")


def choose_version():
    injected = os.getenv("KAGGLE_SCRIPT_VERSION_ID")
    if not injected:
        return await_version(uuid4().hex)
    if re.fullmatch(r"[1-9][0-9]{7,}", injected) is None:
        raise SystemExit("Kaggle supplied an invalid scriptVersionId. No GPU evaluation started.")
    print(f"NAG002_KAGGLE_VERSION_VERIFIED source=Kaggle scriptVersionId={injected}", flush=True)
    return injected


def main():
    url = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{SOURCE_COMMIT}/{SOURCE_PATH}/{LAUNCHER_NAME}"
    with urlopen(url, timeout=60) as response:
        data = response.read()
    if sha256(data).hexdigest() != LAUNCHER_SHA256:
        raise SystemExit("The downloaded launcher differs from the frozen SHA-256.")
    script_version = choose_version()
    with TemporaryDirectory(prefix="nag002-entry-") as directory:
        launcher = Path(directory) / LAUNCHER_NAME
        launcher.write_bytes(data)
        subprocess.run([sys.executable, "-u", str(launcher), "--source-commit", SOURCE_COMMIT,
                        "--script-version-id", script_version], check=True)


if __name__ == "__main__":
    main()
