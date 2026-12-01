# Quickstart

Use [the NVIDIA CUDA installation](installation.md). The default model is the
registered MoM 340M.

```python
from minicells import MiniCells

with MiniCells.open(storage="./memory") as mc:
    cell = mc.cells.create("project")
    mc.cells.write(cell.id, "The Atlas runtime is written in Rust. Mira maintains it.")
    update = mc.query(
        "Mira now also maintains Orbit. Please acknowledge the update.",
        cells=[cell.id],
    )
    assert update.update_committed
    answer = mc.query("Who maintains Orbit?", cells=[cell.id], update=False)
    print(answer.text, answer.finish_reason)
    mc.cells.export(cell.id, "project.cell.zip")
```

Pass cells="auto" or omit cells for ranked selection. Pass cells=[] for a
backbone-only response. For later use, close the runtime and reopen the registry,
or [import the exported Cell](cell-format.md) into another registry. See the
[examples](../../examples) and [known limits](limitations.md).
