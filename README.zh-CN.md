[English](README.md) | 中文

# MiniCells

**基于模型原生状态的神经 Cell SDK**

MiniCells 探索基于模型原生状态构建可独立管理的神经 Cell。通过 Cell，模型状态可以被独立写入、读取、选择和持久化，并为新的模型记忆与状态演化机制提供基础。

## Native MoM SDK

**当前主要产品 · Experimental Developer Preview / Alpha**

Native MoM SDK 是面向 Python 开发者的原生 Cell 状态管理 SDK。它围绕 MoM 模型的原生 recurrent state，提供自然语言写入与查询、显式或自动 Cell 选择，以及 Cell 状态导出、导入和跨进程恢复。

核心能力：

- **Native Cell State**：基于模型原生 recurrent state 创建独立 Cell，并管理其状态。
- **Natural Language I/O**：通过文本向 Cell 写入信息，并使用自然语言查询选定的 Cell。
- **Multi-Cell Access**：支持显式选择一个或多个 Cell，也支持自动选择执行路径。
- **Persistence & Restore**：导出和导入 Cell 状态，并在新进程中恢复后继续使用。

当前独立发行包：

- Distribution：`minicells-native-sdk==0.1.1a1`
- Python import：`minicells_native`
- 示例模型：`linear-moe-hub/MoM-Gated-Deltanet-1.3B`
- 推理精度：FP16

## Quick Start

当前 Alpha 通过独立 wheel 交付。请先取得对应的 wheel 文件，再在独立 Python 环境中安装。

运行环境：

- Linux
- Python 3.11+
- NVIDIA GPU
- 已安装 CUDA-enabled PyTorch，以及与之匹配的 Triton

CPU 推理和原生 Windows 推理目前不受支持。

安装：

```sh
python -m venv .venv
source .venv/bin/activate

python -m pip install /path/to/minicells_native_sdk-0.1.1a1-py3-none-any.whl
python -m pip check
```

最小示例：

```python
from minicells_native import MiniCells

MODEL = "linear-moe-hub/MoM-Gated-Deltanet-1.3B"

with MiniCells.open(
    model=MODEL,
    dtype="fp16",
    storage="./memory",
) as mc:
    cell = mc.create_cell("project")

    saved = mc.write(
        cell.id,
        "The observatory is located in Kyoto.",
    )

    result = mc.query(
        "Where is the observatory?",
        [saved.id],
        update=False,
    )

    print(result.text)
    mc.export_cell(saved.id, "./project-cell.zip")
```

`update=False` 表示只读查询，不提交 Cell 状态更新。

安装细节、模型准备、状态导入导出和跨进程恢复请参阅 [Experimental Release Guide](docs/python-sdk/experimental-release.md)。独立 SDK 的 [包说明](apps/mom-native-cells/README.md) 和 [工程 smoke example](apps/mom-native-cells/examples/release_smoke.py) 也可作为参考。

> **环境隔离：** 独立发行包必须安装在单独的虚拟环境中。仓库根目录的 `mini-cells` distribution 也包含 `minicells_native` 模块；不要将两个 distribution 安装到同一环境，以免文件覆盖或导入冲突。

## Capabilities & Limitations

### 已验证的工程能力

- 创建和管理独立 Cell 状态。
- 向 Cell 写入文本，并执行自然语言查询。
- 显式选择 Cell，以及执行自动选择路径。
- 对多个 Cell 执行联合读取。
- 导出、导入 Cell 状态，并在新进程中恢复后继续写入。

工程 smoke test 验证的是 SDK 的执行、状态管理和恢复行为，不代表自然语言回答质量已经通过验证。

### 已知限制

- **自然语言质量尚未通过。** MCE-002A 的盲审结论为 `QUALITY_FAIL`。回答可能错误、不完整、偏离问题或重复；详见 [MCE-002A audit report](artifacts/experiments/minicells-mce002a-cd52320073b9-codex-review-v1/mce002a-audit-report.md)。
- **自动选择仍属实验能力。** 自动选择执行链路已经具备，但选择质量仍需独立评估。
- **多 Cell 联合执行不等于跨 Cell 综合推理。** 多 Cell 推理能力尚未得到证明。
- **长期持续学习尚未得到证明。** 当前能力不应被理解为已经实现可靠的在线持续学习。
- **模型支持范围有限。** 当前 Developer Preview 面向指定的 MoM 1.3B checkpoint，不代表支持任意模型架构。
- **状态迁移有兼容边界。** Cell archive 绑定模型身份和 Cell schema；恢复时应使用兼容的模型与 SDK 环境。
- **接口仍可能变化。** 当前版本属于 Alpha / Developer Preview，API 和 archive format 可能调整，尚不适合生产环境。

## Repository Map

- [`apps/mom-native-cells/`](apps/mom-native-cells/)：Native MoM SDK 实现与独立发行包。
- [`apps/mom-native-cells/examples/`](apps/mom-native-cells/examples/)：SDK 使用示例和工程 smoke test。
- [`docs/python-sdk/experimental-release.md`](docs/python-sdk/experimental-release.md)：安装、快速开始及 Alpha 使用说明。
- [`research/projects/`](research/README.zh-CN.md)：研究项目索引及各项目的实验记录。
- [`research/governance/`](research/governance/README.md)：研究注册表、协议和治理记录。
- [`shared/`](shared/)：跨研究项目共用的工具。
- [`artifacts/`](artifacts/)：保留的实验产物、报告和工程证据。
- [`tests/`](tests/)：自动化测试与 fixtures。

## Research & License

从[研究项目索引](research/README.zh-CN.md)进入各研究方向。研究协议、实验过程和结果以所属项目为准；本 README 仅介绍当前主要开发产品及其能力边界。

项目许可证见 [LICENSE](LICENSE)。
