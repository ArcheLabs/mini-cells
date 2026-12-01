"""Kaggle script for Gate B-MC. Enable Tesla T4, Internet and GITHUB_TOKEN."""
from pathlib import Path
import runpy
import subprocess
import tempfile

REPO = "https://github.com/ArcheLabs/mini-cells.git"
BRANCH = "codex/sdk-integration-closure"
HISTORY = "f782c676b71fed5544f7102b4589c57826c2e851"
EXPERIMENT = "research/projects/continual-learning/experiments/minicells-sdk-integration-closure"


def run(*args, **kwargs):
    return subprocess.run(args, check=True, timeout=180, **kwargs)


def main():
    with tempfile.TemporaryDirectory(prefix="minicells-multicell-isolation-") as tmp:
        source = Path(tmp) / "source"
        old = Path(tmp) / "historical"
        run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
            "--branch", BRANCH, REPO, str(source))
        run("git", "sparse-checkout", "set", EXPERIMENT, cwd=source)
        old.mkdir()
        run("git", "init", "-q", cwd=old)
        run("git", "remote", "add", "origin", REPO, cwd=old)
        run("git", "config", "remote.origin.promisor", "true", cwd=old)
        run("git", "sparse-checkout", "set", "apps/mom-native-cells/minicells_native", cwd=old)
        run("git", "fetch", "--depth", "1", "--filter=blob:none", "origin", HISTORY, cwd=old)
        run("git", "checkout", "--detach", "FETCH_HEAD", cwd=old)
        launch = runpy.run_path(str(source / EXPERIMENT / "kaggle_gate_a.py"))["launch"]
        launch("multicell_isolation.py", "minicells.sdk.multicell-isolation.v1",
               "CONTROLLED_EFFECTS_AVAILABLE_FOR_REVIEW", "BLOCKED_MULTICELL_UNRESOLVED",
               "minicells-sdk-multicell-isolation", dict(A="PASS", B="FAIL", C="WAIT_GATE_B"),
               launcher_source=source, entry_args=(str(old),),
               completed_decision_key="diagnostic_completed")


if __name__ == "__main__":
    main()
