# MINICELLS-NATIVE-NATURAL-MEMORY-001

The initial execution is a five-Cell development study. GPU results remain pending until
the Kaggle entry records a saved scriptVersionId and returns its verified bundle.

## Phase gates and protocol

| Phase | Evidence |
|---|---|
| Runtime audit | NATIVE_MEMORY_AUDIT.md records the working tree, AR002 provenance, write semantics, default SDK selection and fusion position. |
| Write and restore | The first GPU process writes five natural-language documents, tests append/revision and fork isolation and exports the collection. A second process restores it and compares committed archives, first-hop and second-hop rankings and selected sets. |
| Semantic retrieval | The opt-in SDK Shared Norm path and the AR002 reference path read the same committed states and must produce the same scores and ranking on representative A and B cases. |
| Latent retrieval | Compare all three second-hop mechanisms against joint Shared Norm. Fit hop-expansion thresholds on 12 training groups. Score 18 independent development groups. |
| Independent confirmation | Reserve 30 untouched holdout groups with disjoint facts, entities and expression families. Freeze the acceptance policy after inspecting development only. |
| Capacity and product closure | The first run measures five-Cell latency and memory. Runs at 16, 32 and 64 Cells, three-hop evaluation and product adoption require evidence from the earlier phases. |

## Methods

Each method starts from the same joint ranking over independent working copies of the Cells.
Recurrent continuation evolves the selected Cell on the question and carries that cache into a
joint read with a fixed continuation prompt. Query-conditioned Shared Read records layer inputs
from the first Cell and blends them half and half into a joint candidate read. Joint reranking
reads each candidate with the entry Cell and scores its change in Shared Norm relative to the
original joint read. All answer lanes use the existing equal fusion before output normalization
and projection. A token-read budget bounds the cost.

The router receives question tokens and committed Cell identities and states. Fixture facts
enter only through text writes. The experiment uses annotation labels after routing to calibrate
and score. Shared Norm and write persistence preserve their existing semantics. The production
default stays on its existing path while the alternatives are measured.

Development records first-hop ranking, conditional second-hop ranking and selection,
full-set accuracy and misses by method, seed and expression family. Candidate log probabilities
and free-generation diagnostics are separate for No Memory, Full Read, Automatic and Oracle.
The run publishes source, wheel, model, tokenizer, configuration, fixture hashes and version identity.

## SDK preview

```python
from minicells_native import MiniCells, NativeRetrieval

with MiniCells.load(storage="./memory", max_cells=5) as runtime:
    cell = runtime.create_cell("Research notes")
    runtime.write(cell.id, "The Cedar Gallery opened last spring.")
    policy = NativeRetrieval("recurrent_continuation", max_hops=2)
    result = runtime.query("When did the Cedar Gallery open?", retrieval=policy)
    print(result.response)
```

Set an expansion threshold only after calibration. Leaving the threshold unset runs the
experimental top-two policy whenever two eligible Cells are available. Three-hop retrieval,
natural-language generalization on the reserved holdout, larger capacity and product answer
quality remain pending the preceding stage gates.
