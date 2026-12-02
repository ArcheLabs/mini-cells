# SDK Integration Parity — Gate A

**Status: INTEGRATION_PASS on the frozen Tesla T4.**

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


## Recorded T4 decision

Both original prompts passed in BASE and explicit-Cell modes. Each pair shared
identical output IDs, text and finish reason. All four first-step maximum
absolute logit differences were zero. Reference and public Gold margins were
3.877850539982319 in BASE and 15.090611149556935 with the Cell. Candidate
rankings matched in both tests. The persistent Cell was unchanged.

The complete published artifact set has 16 files with independently verified
byte lengths and SHA-256. Kaggle did not expose the script version ID. The
source commit and publication commit identify the run.

[Original Gate A evidence](https://github.com/ArcheLabs/mini-cells/tree/ff4f0de62810cb1d8ea4723bed4a1c1f389dc1bd/artifacts/experiments/minicells-sdk-integration-closure-239cdbddd8c2)
