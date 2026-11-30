"""Resume NAG003 from the verified Kaggle Version 462 output."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

SOURCE_COMMIT = "b123e8d0e903fe9e4c9a8ff2eeee8fcb2e8b97d2"
TRANSPORT_COMMIT = "dd7d11de0a6097d1994a92cb7cdf63182be122c3"
SOURCE_PATH = "research/projects/continual-learning/experiments/minicells-next-stage"
LAUNCHER = "kaggle_natural_answer_generalization_003.py"
RECOVERY_ONLY = False  # True also permits recovery and GitHub publication on CPU.
FILES = {
    LAUNCHER: "9e8c1ef331aec508e2426f23dab4a96c5ab891dcb9311852cc7708dc8350f6f8",
    "kaggle_natural_answer_generalization.py": "2afcab5cef1de4b2a8e79c6e455678db2290143925874a74d71b32e4d108dd4a",
    "kaggle_native_natural_memory_versioned_recovery.py": "76eba9fe9b58366beb3e7fe8bd5872233edbc11a7190fc3a7473b41c4551dba3",
}


def main():
    remote = f"https://raw.githubusercontent.com/ArcheLabs/mini-cells/{TRANSPORT_COMMIT}/{SOURCE_PATH}"
    with TemporaryDirectory(prefix="nag003-entry-") as folder:
        for name, expected in FILES.items():
            with urlopen(f"{remote}/{name}", timeout=60) as response:
                payload = response.read()
            if sha256(payload).hexdigest() != expected:
                raise SystemExit(f"Frozen launcher checksum mismatch for {name}")
            (Path(folder) / name).write_bytes(payload)
        command = [sys.executable, "-u", str(Path(folder) / LAUNCHER),
                   "--source-commit", SOURCE_COMMIT, "--transport-commit", TRANSPORT_COMMIT]
        if RECOVERY_ONLY:
            command.append("--recovery-only")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
