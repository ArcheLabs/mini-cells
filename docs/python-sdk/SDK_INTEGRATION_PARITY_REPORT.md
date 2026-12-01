# SDK Integration Parity — Gate A

**Status: implemented and CPU fixtures passed. Real T4 result pending.**

Reference calls the existing runtime step and drives greedy decoding and
teacher-forced scoring directly. Public calls query and score_candidates on
one shared loaded model in the same process. Independent working caches are
held for each lane to verify they are distinct. A persistent Cell is checked
before and after the paired runs. Both paths receive the frozen 9+5 groups.
The same pair of generation prompts is tested for BASE and explicit Cell.
Candidate ranking uses the frozen QA pair with both selections.

The public score_candidates method now works with MiniCells.open and
prefills with the same user-text and answer-cue boundaries as public query.
The preview implementation keeps its historical scoring schedule.

The harness records every fed token group, cache fingerprints, raw logits
and Top-5, total and token-level candidate scores, EOS, finish reason and
decoded text. Token sequence, text, finish reason, candidate rank, margin sign,
schedule, cache isolation and persistent Cell integrity are functional checks.
Logit and recurrent state diffs are diagnostic. An INVALID run or Gate A
failure keeps Gate B closed.

Use the [Kaggle launcher](../../research/projects/continual-learning/experiments/minicells-sdk-integration-closure/kaggle_gate_a.py)
with one visible T4, Internet and the existing GITHUB_TOKEN secret. The launcher
installs the pinned dependencies, runs the harness and returns artifacts.
After installing the pinned distribution and selecting one T4, the equivalent
runner command from the repository root is:

```sh
python -I research/projects/continual-learning/experiments/minicells-sdk-integration-closure/gate_a.py ./gate-a-output /tmp/minicells-gate-a-cells
```

CPU regression test: test_gate_a_pairs_public_with_runtime. Full Native MoM
suite plus this test passed with 56 tests and two subtests. No SDK source
path, sample cloning or fresh GPU validation is simulated as real evidence.
