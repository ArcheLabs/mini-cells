[English] | [中文](README.zh-CN.md)

# MiniCells

MiniCells explores whether pretrained language models can be transformed into
Cellular Language Models through independently manageable neural Cells.

**HybridCLM is the current bridge:** a pretrained MoE remains the mature
computational substrate while trainable, reversible Cell mutations are attached
inside the model. The long-term objective is progressive dependency withdrawal
from the original model toward a standalone CLM. HybridCLM may also become a
modular post-training mechanism if controlled comparisons show a genuine
advantage over established PEFT methods.

This repository ships the public HybridCLM toolkit and preserves the historical
MiniCells research record. It does not claim that MoE → standalone CLM,
continual learning, catastrophic-forgetting control, or HybridCLM superiority
to LoRA has been solved.

## Engineering Evidence · Formal Validation Pending

PCU Hybrid Reattachment 001 v3 currently records:

- same-cellular zero-state equivalence passed;
- Cell OFF ranking 6.25%, Cell ON ranking 82.03%;
- causal hybrid consumption and exact restoration supported;
- the alpha=1 locality threshold failed;
- a coarse amplitude sweep found no pre-registered jointly passing point;
- formal validation has not run.

These are engineering boundaries, not a formal HybridCLM result.

## Public API

```python
from minicells import CellMutation, CellPlacement, HybridCLM

hybrid = HybridCLM.from_pretrained(
    "ibm-granite/granite-3.1-1b-a400m-base",
    revision="<immutable-hub-commit>",
)
hybrid.cellularize(CellPlacement(layer=7, experts="all"))
mutation = CellMutation.from_pretrained("<mutation-artifact>")
hybrid.attach(mutation)
hybrid.set_alpha(mutation, 0.75)
```

Install the optional Granite/Hugging Face integration with
`pip install "mini-cells[hybrid]"`. v0.1 supports explicit placement,
inspection, safe safetensors mutation artifacts, attach/detach, alpha scaling,
zero-state diagnostics, and rollback reporting. Only the tested Granite MoE
backend is supported; unknown architectures fail closed.

## Native MoM Python SDK 0.1 release candidate

Use a Linux NVIDIA CUDA environment with the dependencies in the
[installation guide](docs/python-sdk/installation.md). Install the candidate
wheel with the `mom` extra and open the public runtime as follows.

```python
from minicells import MiniCells

with MiniCells.open(storage="./my-memory") as mc:
    cell = mc.cells.create("project-notes")
    mc.cells.write(cell.id, "The Atlas runtime uses Rust and is maintained by Mira.")
    reply = mc.query("What language does the Atlas runtime use?", cells=[cell.id], update=False)
    print(reply.text, reply.finish_reason)
```

Normal queries update their selected Cells using the user input. Pass
`update=False` for read-only work. Automatic addressing uses experimental
Top-K when uncalibrated. Review the
[quickstart](docs/python-sdk/quickstart.md),
[capability limits](docs/python-sdk/limitations.md), and
[release gates](docs/python-sdk/SDK_RELEASE_CHECKLIST.md).

## Repository map

- [`src/minicells/hybrid/`](src/minicells/hybrid/): public HybridCLM API.
- [`docs/hybrid-clm/`](docs/hybrid-clm/): API, artifact, placement, safety, and status docs.
- [`research/projects/`](research/README.md): four research projects, each containing its experiment units and historical context.
- [`research/governance/`](research/governance/README.md): shared registry, protocols, audits, and research indexes.
- [`shared/`](shared/): cross-project Python and Kaggle tools.
- [`scripts/`](scripts/README.md): repository-level maintenance and release entrypoints.
- [`research/governance/archive/github-workflows/`](research/governance/archive/github-workflows/): archived one-shot research workflows (not active Actions).
- [`artifacts/`](artifacts/): repository-wide release assets and public engineering evidence; experiment results live with their project.
- [`tests/`](tests/): unit, integration, research, and public fixtures.
- [`docs/integrations/minijam.md`](docs/integrations/minijam.md): MiniCells/MiniJAM ownership boundary.

## Research status and non-goals

Automatic optimal placement, generic MoE support, standalone conversion, new
router training, formal HybridCLM execution, LoRA superiority, production JAM
execution, and a general continual-learning solution are explicitly out of
scope for this prerelease.

## License

See [LICENSE](LICENSE).

## Research navigation

Start from the [research project index](research/README.md). Current research
definitions, notebooks, and results are kept with their owning project and
experiment; the shared registry is an index rather than a separate experiment
home.

## Native MoM Python SDK

The [Native MoM SDK developer preview](apps/mom-native-cells/README.md)
uses a pinned MoM 1.3B checkpoint and an FP16 recurrent runtime on one Tesla T4.
See the [SDK documentation](docs/python-sdk/python-api.md) for the public API.
