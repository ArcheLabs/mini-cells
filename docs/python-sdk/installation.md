# Install the Native MoM SDK

Use Python 3.11 or later on Linux, Git, and one NVIDIA GPU. Prepare the CUDA-enabled
PyTorch and its compatible Triton build before installing the SDK. Tesla T4
uses FP16. Native BF16 requires hardware capability. CPU and Windows inference
raise an error. Select one visible GPU with CUDA_VISIBLE_DEVICES if necessary.

In the Python environment that already has the CUDA stack:

```sh
python -c 'import torch, triton; print(f"torch=={torch.__version__}"); print(f"triton=={triton.__version__}")' > cuda-constraints.txt
python -m pip install -c cuda-constraints.txt 'mini-cells[mom] @ file:///absolute/path/mini_cells-0.2.0a2-py3-none-any.whl'
python -m pip check
python -c 'from minicells import MiniCells, Cell, QueryResult'
```

Use the candidate wheel from the implementation handoff. The package resolves
Transformers 4.51.3 and FLA 0.2.2. The CUDA constraints hold the installed
PyTorch and Triton versions fixed. See [release gates](SDK_RELEASE_CHECKLIST.md)
for the verified installation scope.

First open obtains registered immutable model and tokenizer revisions and the
pinned upstream MoM source commit. Use cache_dir to share downloaded assets
across registries. For offline use pass snapshot and tokenizer directories named
by their immutable revisions and the clean MoM source checkout. Use a dedicated
asset cache if the 340M revision directory also contains files outside the
registered asset manifest.
