# SDK Integration Closure baseline

The frozen primary target is MoM 1.3B on Tesla T4, FP16, 24 layers. Baseline
identity comes from the real SDK smoke and is cross-checked against the
historical model manifest and successful Memory Bridge. The Native SDK API is
0.1.0. The root public distribution used in the T4 smoke is mini-cells 0.2.0a2.

The [environment manifest](../../research/projects/continual-learning/experiments/minicells-sdk-integration-closure/environment-manifest.json)
pins the model, tokenizer and MoM revisions, weight and tokenizer SHA-256,
CUDA 13.0, PyTorch 2.11.0+cu130, Triton 3.6.0, FLA 0.2.2, Transformers
4.51.3 and the tested HF/Tokenizer/Safetensors versions. Both paired lanes
use the same existing T4 recurrent profile and the historical L2 Norm
policy BT=32, num_warps=4, num_ctas=1, num_stages=3.

The [dataset manifest](../../research/projects/continual-learning/experiments/minicells-sdk-integration-closure/dataset-manifest.json)
records immutable GitHub commits, paths, byte lengths and SHA-256 for the
historical assets. The prior parity run supplies both exact 9+5 token groups.
The original SDK smoke provides the Gate A Cell text, historical venue and
later conflicting venue used as the scoring candidate pair. Gold vs
distractor ranking is compared for parity, independent of ranking quality.

The successful nine-case Memory Bridge is preserved. The Repair artifact
contains 18 answerable and six no-answer cases and the original selection
results. The SDK smoke contains 24 runs across two model sizes. A frozen
24-task 1.3B quality rubric with per-task gold and memory-dependency labels
has yet to be identified. See the separate generation quality report.
