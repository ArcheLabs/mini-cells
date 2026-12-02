"""Run MCE001 FAST in a Kaggle GPU T4 x2 session."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

SOURCE = "d222faf7d75a30f99ac39ea41950f03a36016ec4"
MODE = "fast"
RESUME_DIR = None  # Optional path to a mounted Saved Output mce001_checkpoint directory.
FILES = (
    ("research/projects/continual-learning/experiments/minicells-mvp-evaluation/kaggle_mce001.py", "6f8e34ae12d6aad7f0ea666f7701bba7840f5787b2e0ec5c6ddd4ce6cd548bd8"),
    ("research/projects/continual-learning/experiments/minicells-next-stage/kaggle_natural_answer_generalization.py", "2afcab5cef1de4b2a8e79c6e455678db2290143925874a74d71b32e4d108dd4a"),
)


def main():
    base = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{SOURCE}"
    with TemporaryDirectory(prefix=f"mce001-{MODE}-entry-") as folder:
        for path, digest in FILES:
            with urlopen(f"{base}/{path}", timeout=60) as remote:
                payload = remote.read()
            if sha256(payload).hexdigest() != digest:
                raise SystemExit(f"Frozen file checksum mismatch: {path}")
            (Path(folder) / Path(path).name).write_bytes(payload)
        command = [sys.executable, "-u", str(Path(folder) / "kaggle_mce001.py"),
                   "--source-commit", SOURCE, "--mode", MODE]
        if RESUME_DIR is not None:
            command.extend(["--resume-dir", str(RESUME_DIR)])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
