# Python API

`from minicells import MiniCells, Cell, QueryResult` exposes the Native MoM SDK.
Existing HybridCLM, CellMutation, and CellPlacement imports continue to work.

```python
MiniCells.open(model=DEFAULT_MODEL, storage="./minicells_data", device="cuda",
               dtype="auto", max_cells=8, write_chunk_size="auto",
               selection_threshold=None, *, selection_top_k=2, cache_dir=None,
               source=None, tokenizer=None)
mc.query(prompt, cells="auto", *, update=True, max_new_tokens=128, temperature=0,
         weights=None)
```

The context manager holds an exclusive storage lock. `close()` releases it.
`load()` and `open_preview()` remain development entries with their own T4
profile and historical query defaults. The `cell_ids` alias is mutually
exclusive with `cells`. Weights apply to explicit selection and must be positive.
Query input plus output budget is limited to 2,048 tokens. Budgets range from 1
to 512 and temperature from 0 to 2.

| Operation | Behavior |
| --- | --- |
| `cells.create(name)`, `get(id)`, `list()` | Full-State v2 creation and metadata inspection |
| `cells.write(id, text, chunk_size="auto", progress=None, cancelled=None, resume=True, expected_revision=None)` | Text write with a revision receipt or None on cancellation |
| `cells.append(...)` | Alias for write |
| `cells.fork(id, name=None)` | Independent artifact with new ID and parent metadata |
| `cells.revisions(id)`, `delete(id)` | Inspect revision metadata or delete the Cell |
| `cells.export(id, path)`, `import_cell(path)` | Preserve Cell ID and revision |
| `cells.export_collection(path, cell_ids=None)`, `import_collection(path)` | Transfer a collection with conflict checks |
| `configure_selector(artifact)` | Install compatible calibration or clear it with None |

Each query processes the exact tokenized user input in a fresh working stream.
The SDK saves the snapshot before the answer cue and decode. Successful
generation commits all selected Cells in one transaction when update is true.
Revision and state hashes are returned for candidates, while updated_cell_ids
contains the Cells actually committed. Read-only uses the same forward path.
Cells remain independent during joint computation. See [format](cell-format.md).

QueryResult includes text, mode, candidate_cell_ids, selected_cell_ids,
cell_scores, fallback_reason, latency, generation_tokens, updated_cell_ids,
cell_revisions_before, cell_revisions_after, state_hashes_after, update_committed,
finish_reason, and diagnostics. Compatibility properties include response,
selected_cells, selection_mode, no_match, fusion_mode and cell_revisions.
Finish reason is eos or length. Generation token counts exclude EOS.

Public errors are available in `minicells.exceptions`, including
CellStateIncompleteError, CellTransactionError, GenerationError, and the
existing Cell lifecycle and model loading errors.
