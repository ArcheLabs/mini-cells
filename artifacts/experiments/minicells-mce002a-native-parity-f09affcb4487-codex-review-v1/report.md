# MCE-002A Native Baseline Parity 复核

双 T4 耗时 752.121 秒。48 条记录、16 组查询 Token 匹配。远程发布提交为 `dc7ee6ed8c09a999c001cf628557d7dffd2fa311`。已按发布清单校验文件大小与 SHA-256。

**诊断结论：原生上下文也未建立合格的回答质量基准，单 Cell 功能等价尚未证实。**

| 指标 | Native Base | Native Full Context | Single Cell |
| --- | ---: | ---: | ---: |
| 正确 | 0/16 | 4/16 | 6/16 |
| 完整 | 7/16 | 11/16 | 14/16 |
| 相关 | 11/16 | 3/16 | 2/16 |
| 严重重复 | 14/16 | 5/16 | 5/16 |
| 矛盾 | 1/16 | 1/16 | 0/16 |
| 可用 | 0/16 | 1/16 | 1/16 |
| EOS | 0/16 | 0/16 | 0/16 |

所有生成均耗尽 96 Token。可用表示正确、完整、相关且无严重重复或矛盾。逐条审阅 19 条新输出。另 29 条在题目、答案、别名、事实和原始文本逐字匹配时沿用先前的 Codex 标签。新输出审阅时隐藏通道。此报告待负责人确认。

相对 Full Context，Single Cell 按正确性为 3 胜、1 负、12 平，只有 2/16 的生成 Token 完全相同。两个通道唯一可用回答来自同一题。Full Context 独有的正确题是 Odette Chase Vale 的站点所有者。它答出了 Blue Labs，随后反复复述，完整输出仍不可用。

查询前，Full Context 的 24 层均有 recurrent 与 conv state，Cursor 为 558。Single Cell 的 24 层均有 recurrent state，conv state 为 0 层，Cursor 为 0。该差异得到实测确认。两条执行路径还涉及不同的写读入口，当前证据无法单独归因于 Conv State 或 Cursor。Native Full Context 使用同一固定 T4 推理实现，因此本对照也无法把模型自身能力与共同的 Prompt 或推理路径影响完全分离。

保留此前 MCE-002A 的签核判定。此结果未提供可复现的 SDK 生成边界错误。原生上下文和单 Cell 仅各 1/16 可用，同样的低可用率不足以支持功能等价或发布通过。

[原始结果](https://github.com/ArcheLabs/mini-cells/tree/dc7ee6ed8c09a999c001cf628557d7dffd2fa311/artifacts/experiments/minicells-mce002-native-parity-f09affcb4487)
