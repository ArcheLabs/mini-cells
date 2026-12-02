# Changelog

## 0.2.0a2 — Native MoM SDK 0.1 release candidate

- Expose the stateful MoM interaction through `MiniCells.open()` and the existing Native Cell lifecycle.
- Commit only user-input state after successful generation, with a registry transaction for multi-Cell updates.
- Create Full-State v2 Cells and allow read-only use of compatible v1 bundles.
- Report calibrated or uncalibrated joint Shared Read Output Norm selection separately from answer generation.
- Keep the HybridCLM API and the historical `MiniCells.load()` preview entry point.
- Real CUDA smoke and human generation review are required for public release.

## 0.2.0a1 — HybridCLM prerelease

- Added the public `HybridCLM`, `CellPlacement`, `CellMutation`, and
  `ModelInspection` API.
- Added the fail-closed Granite MoE backend and safetensors mutation schema.
- Added alpha scaling, attach/detach, zero-state and restoration reports.
- Consolidated deterministic fixtures under `tests/fixtures/` and archived
  CLM-0.4 documentation without rewriting historical evidence.
- Formal HybridCLM execution remains not started.
