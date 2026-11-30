# MiniCells Native MoM Python SDK

The Multi-Cell Developer MVP uses the pinned MoM 1.3B backbone on one visible Tesla T4. Each Cell owns its own Full-State snapshot. The model parameters remain frozen and shared. Python 3.11+ and CUDA PyTorch are required.

```bash
python -m pip wheel --no-deps ./apps/mom-native-cells -w dist
python -m pip install dist/minicells_native_sdk-0.1.0-py3-none-any.whl
python apps/mom-native-cells/examples/multicell.py ./demo-state
```

The example writes three Cells, queries their states independently and together, exports a collection, and launches a fresh Python process to import and query it again. It prints the model output and which Cells were used so you can inspect generation directly.

```python
from minicells_native import MiniCells

with MiniCells.load(storage="./minicells_data", selection_top_k=2) as runtime:
    people = runtime.create_cell("people")
    project = runtime.create_cell("project")
    people = runtime.write(people.id, "Alice is a software engineer. Alice uses Python.")
    project = runtime.write(project.id, "The Alder project is implemented in Rust.")
    runtime.write(project.id, "Alder provides distributed computation.",
                  expected_revision=project.revision)

    result = runtime.query("What does Alice do and what language does Alder use?",
                           cell_ids=[people.id, project.id], max_new_tokens=32)
    print(result.response, result.selected_cells, result.diagnostics["fusion_weights"])

    auto = runtime.query("What language is Alder implemented in?", max_new_tokens=32)
    print(auto.cell_scores, auto.fallback_reason)

    baseline = runtime.query("What is the capital of France?", cell_ids=[], max_new_tokens=32)
    runtime.export_bundle("example.bundle")
```

## Selection and fusion

- Omit `cell_ids` for joint Read All. Each Cell keeps its own temporary state while all Cells share the fused hidden stream. The default rank is the negative Routed Relative Residual over actual native Top-2 inputs. Unwritten Cells are scored but ineligible for selection.
- Provide a development-fitted calibration artifact with `MiniCells.load(calibration=...)` or `configure_selector(...)`. The artifact binds to the model, query profile and `selection_top_k`. The policy fits abstention on the best score and separately fits how far below the best score another Cell can rank and still be included. It fits both on development queries. Older Shared Read Output Norm artifacts are incompatible and produce backbone-only fallback.
- Without compatible calibration, automatic queries still report all scores and generate with the backbone only. A calibrated query can separately return `no_match`. `cell_ids=[]` always requests backbone-only generation.
- Pass explicit IDs to bypass selection. By default selected Cells contribute equally. Optional `weights=[...]` supplies one nonnegative weight per explicit ID. The runtime normalizes weights and uses a canonical execution order. The runtime mixes each Cell's routed and shared outputs before the layer's single output normalization and projection.
- Joint scoring uses every Cell. Generation reruns the same hierarchical reader with the selected subset. Both passes use separate caches restored from the same pinned revisions. Both start with fresh convolution history and cursor. The generated tokens advance only the temporary query caches.
- `diagnostic_residual=True` on a Read All query adds the Shared Read Output Norm comparison. Routed Relative Residual already drives the default ranking.

## Candidate probability

```python
scores = runtime.score_candidates(
    "What language is Alder implemented in?", ["Rust", "Java"], cell_ids=[project.id]
)
print(scores.candidate_logp, scores.candidate_token_logp)
```

Use `cell_ids=[]` for a no-memory probability baseline. Candidate scoring teacher-forces each answer into a fresh cache and returns sum and per-token log probabilities. Compare candidates of similar token length when using summed scores. Keep free-generation Exact Match as a separate metric.

## Lifecycle and telemetry

Use `list_cells`, `get_cell`, `fork_cell` (or `clone_cell`), and `delete_cell`. A fork gets a new ID and retains its parent ID. `export_cell` and `import_cell` preserve IDs, revision and validated state. `export_bundle` and `import_bundle` atomically transfer a collection into an empty or non-conflicting registry. Weights are loaded once by `MiniCells.load`.

`write` continues the committed recurrent state. Every new document starts with fresh convolution history and cursor. An interrupted write can resume from a checkpoint for the same document and revision. The finished revision is atomically committed. `expected_revision` rejects stale callers. A registry is exclusive to one process. Threaded callers are supported through serialized operations because the native adapter scopes forward hooks around the shared model.

`QueryResult` exposes response, selected IDs, all measured scores, revisions, fallback reason, normalized weights, scoring/selection/fusion/generation latency, and peak CUDA allocation. Fusion time covers the selected Cells' native per-layer attention reads and output mixing. The result from `write` records a document hash, token count, revisions and elapsed time. The SDK does not log raw content.

The historical `open_preview` and `open` interfaces keep their original selection and state semantics. The MVP uses `load`. See the [architecture and acceptance audit](MVP-AUDIT.md) for the validation scope.

The [local Web demo and its historical diagnostics](WEB-DEMO.md) are documented separately.
