# MiniCells Native SDK Experimental Developer Preview

Install the standalone `minicells-native-sdk` wheel in a dedicated environment
on Linux. The root `mini-cells` research toolkit also ships `minicells_native`.
Use dedicated environments for the two distributions to avoid overlapping files.
Prepare a CUDA-enabled PyTorch and matching Triton stack for real inference.
The published package imports as `minicells_native`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install /path/to/minicells_native_sdk-0.1.1a1-py3-none-any.whl
python -m pip check
python -c 'from minicells_native import MiniCells, Cell, QueryResult'
```

## Quick start

```python
from minicells_native import MiniCells

MODEL = "linear-moe-hub/MoM-Gated-Deltanet-1.3B"
with MiniCells.open(model=MODEL, dtype="fp16", storage="./sender") as sdk:
    cell = sdk.create_cell("Observatory")
    saved = sdk.write(cell.id, "The observatory is in Kyoto.")
    result = sdk.query("Where is the observatory?", [saved.id], update=False)
    print(result.text)
    sdk.export_cell(saved.id, "./observatory.zip")

with MiniCells.open(model=MODEL, dtype="fp16", storage="./receiver") as sdk:
    restored = sdk.import_cell("./observatory.zip")
    sdk.write(restored.id, "The observatory opens before dawn.")
```

Use distinct storage directories. The archive binds model identity and Cell
schema. Use `update=False` for reads that should leave committed state intact.
The current public default is a stateful query for selected Cells.

[Standalone example and engineering smoke](../../apps/mom-native-cells/examples/release_smoke.py)
demonstrates single and multiple Cells, explicit and automatic selection, export,
and fresh-process restore and continued writing. Run it with
`python apps/mom-native-cells/examples/release_smoke.py` in the standalone GPU
environment. It asserts SDK behavior independent of answer correctness.

## Compatibility and limitations

Python 3.11+ is the distribution requirement. CUDA inference is a Linux
runtime requirement. Native Windows and CPU model inference are unsupported.
Linux Python 3.11 CPU fixtures validate packaging and SDK mechanics. The
historical T4 environment used Python 3.13, PyTorch 2.11.0+cu130, CUDA 13.0,
Triton 3.6.0, FLA 0.2.2 and Transformers 4.51.3. This exact wheel needs real GPU
verification before an engineering release. Windows users can use a Linux
environment if their WSL GPU and CUDA stack are supported and validated.

Automatic selection is experimental. Generation quality, long-term continual
learning, competitive routing and multi-Cell reasoning remain research
questions. Alpha interfaces and archive formats may change. Retain model
identity, SDK version and the original archive when transferring data.
