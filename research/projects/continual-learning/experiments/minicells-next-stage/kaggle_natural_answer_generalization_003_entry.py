"""Paste into a Kaggle Python Script, then Save & Run with Tesla T4."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

SOURCE_COMMIT = "b123e8d0e903fe9e4c9a8ff2eeee8fcb2e8b97d2"
SOURCE_PATH = "research/projects/continual-learning/experiments/minicells-next-stage"
LAUNCHER = "kaggle_natural_answer_generalization_003.py"
FILES = {
    LAUNCHER: "00d82e6ae1e76c2bac13a16f6d7bdcced82c3afe6a2a0975c4195581fb231c1b",
    "kaggle_natural_answer_generalization.py": "2afcab5cef1de4b2a8e79c6e455678db2290143925874a74d71b32e4d108dd4a",
}


def main():
    remote = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{SOURCE_COMMIT}/{SOURCE_PATH}"
    with TemporaryDirectory(prefix="nag003-entry-") as folder:
        for name, expected in FILES.items():
            with urlopen(f"{remote}/{name}", timeout=60) as response:
                payload = response.read()
            if sha256(payload).hexdigest() != expected:
                raise SystemExit(f"Frozen launcher checksum mismatch for {name}")
            (Path(folder) / name).write_bytes(payload)
        subprocess.run([sys.executable, "-u", str(Path(folder) / LAUNCHER),
                        "--source-commit", SOURCE_COMMIT], check=True)


if __name__ == "__main__":
    main()
