"""Paste this entry into a Kaggle Python notebook or script and run it on T4."""
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

# If Kaggle does not inject the ID, paste this run's actual scriptVersionId.
SCRIPT_VERSION_ID = ""

SOURCE_COMMIT = "f4c2c919c1aa24a5b81f2717074caf76c422b673"
SOURCE_PATH = "research/projects/continual-learning/experiments/minicells-next-stage"
LAUNCHER_NAME = "kaggle_associative_retrieval_002.py"
LAUNCHER_SHA256 = "52594c5b432196e6631ea8acb49cfb9e7b0f5aadb62b98d79b2e9068bbc8e0d5"


def main():
    injected = os.getenv("KAGGLE_SCRIPT_VERSION_ID")
    if injected and SCRIPT_VERSION_ID and injected != SCRIPT_VERSION_ID:
        raise SystemExit("SCRIPT_VERSION_ID disagrees with the ID injected by Kaggle.")
    script_version = injected or SCRIPT_VERSION_ID
    if re.fullmatch(r"[1-9][0-9]*", script_version) is None:
        raise SystemExit("Set SCRIPT_VERSION_ID to the actual scriptVersionId from this saved Kaggle version.")

    url = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{SOURCE_COMMIT}/{SOURCE_PATH}/{LAUNCHER_NAME}"
    with urlopen(url, timeout=60) as response:
        data = response.read()
    if sha256(data).hexdigest() != LAUNCHER_SHA256:
        raise SystemExit("The downloaded launcher differs from the frozen SHA-256.")
    with TemporaryDirectory(prefix="ar002-entry-") as directory:
        launcher = Path(directory) / LAUNCHER_NAME
        launcher.write_bytes(data)
        subprocess.run([sys.executable, "-u", str(launcher), "--source-commit", SOURCE_COMMIT,
                        "--script-version-id", script_version], check=True)


if __name__ == "__main__":
    main()
