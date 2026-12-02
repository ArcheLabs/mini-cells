# MiniCells Native SDK

Experimental Developer Preview for writing, reading and transferring native MoM Cell state from Python. The standalone distribution is `minicells-native-sdk`. Its import name is `minicells_native`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install dist/minicells_native_sdk-0.1.1a1-py3-none-any.whl
python -m pip check
python -c 'from minicells_native import MiniCells, Cell, QueryResult'
```

For model execution use Linux, Git, one visible supported NVIDIA GPU, and a tested CUDA PyTorch/Triton stack. Run the standalone [engineering example](examples/release_smoke.py) with `python apps/mom-native-cells/examples/release_smoke.py` to exercise writes, explicit and automatic reads, archive export, and a fresh-process import followed by a continued write. `MiniCells.open()` is the supported entry point, and `update=False` makes a query read-only.

See [standalone installation and quick start](https://github.com/ArcheLabs/mini-cells/tree/main/docs/python-sdk) for the documentation directory, and [experimental-release.md](../../docs/python-sdk/experimental-release.md) in the candidate checkout for the version-specific guide. The root `mini-cells` toolkit shares a module name with this wheel, so use distinct environments.

This Alpha verifies SDK behavior separately from model quality. Natural-language recall, automatic selection quality, multi-Cell reasoning, and long-term continual learning remain under study. See the [historical architecture and MVP audit](MVP-AUDIT.md) for the `MiniCells.load()` research path and the [web demo notes](WEB-DEMO.md) for separate historical web diagnostics.
