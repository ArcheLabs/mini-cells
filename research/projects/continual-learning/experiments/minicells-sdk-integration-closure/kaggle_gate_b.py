"""Kaggle Gate B retry. Runs Bridge and reuses previous completed evidence."""
from pathlib import Path
import runpy
import subprocess
import tempfile

REPO = "https://github.com/ArcheLabs/mini-cells.git"
BRANCH = "codex/sdk-integration-closure"
EXPERIMENT = "research/projects/continual-learning/experiments/minicells-sdk-integration-closure"


def main():
    with tempfile.TemporaryDirectory(prefix="minicells-gate-b-launcher-") as directory:
        source = Path(directory) / "launcher"
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        "--branch", BRANCH, REPO, str(source)], check=True, timeout=180)
        subprocess.run(["git", "sparse-checkout", "set", EXPERIMENT], cwd=source, check=True, timeout=120)
        helpers = runpy.run_path(str(source / EXPERIMENT / "kaggle_gate_a.py"))
        helpers["launch"]("gate_b.py", "minicells.sdk.integration-closure.gate-b.v1",
                          "MEMORY_REGRESSION_PASS", "BLOCKED_MEMORY_REGRESSION",
                          "minicells-sdk-memory-regression",
                          dict(A="PASS", B="INCOMPLETE", C="WAIT_GATE_B", D="WAIT_GATE_C"),
                          launcher_source=source, entry_args=("--bridge-retry",),
                          completed_failure_gate="B")


if __name__ == "__main__":
    main()
