"""Run NAG003 FAST on Kaggle GPU T4 x2."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

SOURCE = "2cb0b6b6e8e429c1559b1b3e61b761af206d646c"
ROOT = "research/projects/continual-learning/experiments/minicells-next-stage"
MODE = "fast"
LAUNCHER = "kaggle_nag003_accelerated.py"
FILES = {
    LAUNCHER: "1fde77a43c44b769b11b4bf66af0c0974b2836f006d24e35e932d0225c699b2e",
    "kaggle_natural_answer_generalization.py": "2afcab5cef1de4b2a8e79c6e455678db2290143925874a74d71b32e4d108dd4a",
}


def main():
    url = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{SOURCE}/{ROOT}"
    with TemporaryDirectory(prefix=f"nag003-{MODE}-entry-") as folder:
        for name, expected in FILES.items():
            with urlopen(f"{url}/{name}", timeout=60) as response:
                payload = response.read()
            if sha256(payload).hexdigest() != expected:
                raise SystemExit(f"Pinned launcher checksum mismatch for {name}")
            (Path(folder) / name).write_bytes(payload)
        subprocess.run([sys.executable, "-u", str(Path(folder) / LAUNCHER),
                        "--source-commit", SOURCE, "--mode", MODE], check=True)


if __name__ == "__main__":
    main()
