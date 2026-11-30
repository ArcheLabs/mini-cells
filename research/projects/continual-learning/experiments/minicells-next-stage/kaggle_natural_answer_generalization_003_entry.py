"""Paste into a Kaggle Python Script, then Save & Run with Tesla T4."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

SOURCE_COMMIT = "5e2bd716a2ee526cedda50cee350a2a845b59800"
SOURCE_PATH = "research/projects/continual-learning/experiments/minicells-next-stage"
LAUNCHER = "kaggle_natural_answer_generalization_003.py"
FILES = {
    LAUNCHER: "780021df0e61c9a4918215f2850690bf6156cc0dbbf89af97ffa67021ba8a080",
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
