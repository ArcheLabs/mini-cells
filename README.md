English | [中文](README.zh-CN.md)

# MiniCells

MiniCells explores how to build independently managed neural Cells from a
model's native state. Cells let model state be written, read, persisted,
selected, and transferred independently, providing a foundation for new
approaches to model memory and state evolution. Our long-term goal is to
enable collaborative continual learning through test-time training (TTT).

## Native MoM SDK

**Current experimental product · Experimental Developer Preview / Alpha**

At the MVP stage, MiniCells uses a base model to test core Cell capabilities.
The Native MoM SDK works with the MoM model's native recurrent state. It
supports natural-language writes and queries, explicit or automatic Cell
selection, Cell state export and import, cross-process restore, and multi-Cell
routing.

### Core capabilities

- **Native Cell State** — Create independent Cells from the model's native recurrent state and manage their state.
- **Natural Language I/O** — Write information to a Cell as text and query selected Cells in natural language.
- **Multi-Cell Access** — Explicitly select one or more Cells, or use the automatic selection path.
- **Persistence & Restore** — Export and import Cell state, then restore and continue using it in a new process.

### Standalone package

- Distribution — `minicells-native-sdk==0.1.1a1`
- Python import — `minicells_native`
- Example model — `linear-moe-hub/MoM-Gated-Deltanet-1.3B`
- Inference precision — FP16

## Quick Start

This Alpha is distributed as a standalone wheel. Obtain the wheel and install
it in a dedicated Python environment.

### Runtime requirements

- Linux
- Python 3.11+
- NVIDIA GPU
- CUDA-enabled PyTorch and a compatible Triton installation

### Installation

```sh
python -m venv .venv
source .venv/bin/activate

python -m pip install /path/to/minicells_native_sdk-0.1.1a1-py3-none-any.whl
python -m pip check
```

### Minimal example

```python
from minicells_native import MiniCells

MODEL = "linear-moe-hub/MoM-Gated-Deltanet-1.3B"

with MiniCells.open(
    model=MODEL,
    dtype="fp16",
    storage="./memory",
) as mc:
    cell = mc.create_cell("project")

    saved = mc.write(
        cell.id,
        "The observatory is located in Kyoto.",
    )

    result = mc.query(
        "Where is the observatory?",
        [saved.id],
        update=False,
    )

    print(result.text)
    mc.export_cell(saved.id, "./project-cell.zip")
```

Use `update=False` to make a query read-only and leave the committed Cell
state intact.

See the [Experimental Release Guide](docs/python-sdk/experimental-release.md)
for installation, model setup, state export and import, and cross-process
restore. The [standalone SDK README](apps/mom-native-cells/README.md) and
[engineering smoke example](apps/mom-native-cells/examples/release_smoke.py)
provide further details.

## Capabilities & Limitations

### Verified engineering capabilities

- Create and manage independent Cell state.
- Write text to a Cell and query it in natural language.
- Select Cells explicitly and exercise the automatic selection path.
- Read from multiple Cells jointly.
- Export and import Cell state, then restore it in a new process and continue writing.

The engineering smoke test validates SDK execution, state management, and
restore behavior. Natural-language answer quality is assessed separately.

### Known limitations

- **Natural-language answer quality has yet to pass evaluation.** The MCE-002A blind review returned `QUALITY_FAIL`. Answers may be incorrect, incomplete, off-topic, or repetitive. The base model's capabilities are the primary limitation here. See the [MCE-002A audit report](artifacts/experiments/minicells-mce002a-cd52320073b9-codex-review-v1/mce002a-audit-report.md).
- **Automatic selection is experimental.** The execution path is available, and selection quality still needs independent evaluation.
- **Cross-Cell reasoning remains unproven.** The SDK supports joint reads across Cells. The ability to combine their contents through reasoning has yet to be demonstrated.
- **Long-term continual learning remains unproven.** Reliable online continual learning is still a research goal.
- **Model support is limited.** This Developer Preview targets the designated MoM 1.3B checkpoint. Support for other architectures remains outside the preview's scope.
- **State transfer has compatibility requirements.** A Cell archive is tied to a model identity and Cell schema. Use a compatible model and SDK environment when restoring it.
- **Interfaces may change.** This Alpha Developer Preview is intended for experimentation. The API and archive format may change before production use.

## Repository Map

- [`apps/mom-native-cells/`](apps/mom-native-cells/) — Native MoM SDK implementation and standalone package.
- [`apps/mom-native-cells/examples/`](apps/mom-native-cells/examples/) — SDK examples and the engineering smoke test.
- [`docs/python-sdk/experimental-release.md`](docs/python-sdk/experimental-release.md) — Installation, quick start, and Alpha usage guidance.
- [`research/projects/`](research/README.md) — Research project index and experiment records.
- [`research/governance/`](research/governance/README.md) — Research registry, protocols, and governance records.
- [`shared/`](shared/) — Tools shared across research projects.
- [`artifacts/`](artifacts/) — Archived experiment artifacts, reports, and engineering evidence.
- [`tests/`](tests/) — Automated tests and fixtures.

## Research & License

The [research project index](research/README.md) is the starting point for
exploring each research direction. Each project maintains its own protocols,
experiment records, and results. This README describes the current primary
product and the scope of its capabilities.

See [LICENSE](LICENSE) for the project license.
