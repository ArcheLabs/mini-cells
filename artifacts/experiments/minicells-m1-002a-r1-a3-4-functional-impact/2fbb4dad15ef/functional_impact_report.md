# A3.4 Functional Impact

**NO_FUNCTIONAL_EFFECT_OBSERVED**

Every matched query retained its gold-answer order and strict correctness across all six lanes.

## Episode accuracy

| Arm | P0-A | P0-E | A1-E | A2-E | B1-E | B2-E |
|---|---:|---:|---:|---:|---:|---:|
| reference | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| anchor | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| encoding | 11/12 | 11/12 | 11/12 | 11/12 | 11/12 | 11/12 |
| candidates | 8/12 | 8/12 | 8/12 | 8/12 | 8/12 | 8/12 |
| wording | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |
| combined | 6/12 | 6/12 | 6/12 | 6/12 | 6/12 | 6/12 |

## Paired outcome changes

Direction is left to right. Episode success requires all four strict positive margins.

| Comparison | Affected arm | Episode gains | Episode losses | Query gains/losses | Gold order changes |
|---|---|---|---|---:|---:|
| All | All | 0 | 0 | 0/0 | 0 |

- Process history — ARMS_FUNCTIONALLY_MATCH
- P0 Live versus restored — MATCHED
- Historical-bound numerical probe — FAIL
- Scope — frozen 12-episode development benchmark. Historical M1-002A Cell and A3.4 Full-State are distinct paths.

Pause broad numerical tracing for this benchmark and investigate the observed generalization limits.
