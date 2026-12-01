# MCE-001 FULL · 语义审计草稿

**状态**　AI 辅助逐条复核完成，等待人工签核。  
**运行**　bf8323653e57 · 发布提交 016ab711e781063cbde0f431e61eef82527ccf12

## 覆盖与判定规则

复核了全部 57 条，逐条交叉核对冻结事实、问题、Gold、审计队列和对应通道的原始输出。只有目标实体、属性和限定条件均明确对应时，才计为正确。若文本提出彼此冲突的目标答案且未撤回，则暂列不明确。回答问题后继续生成其他内容仍可计入正确提取。审计草稿与原始自动评分分别保存。

| 队列 | 条数 | 正确 | 错误或未答 | 不明确 | 确认漏判 |
|---|---:|---:|---:|---:|---:|
| 全文包含 Gold、自动提取失败 | 19 | 1 | 16 | 2 | 1 |
| 固定随机抽查 | 38 | 11 | 27 | 0 | 0 |
| 全部 | 57 | 12 | 43 | 2 | 1 |

38 条随机抽查的二元提取结果均与自动评分一致。18 条触发全文包含但未确认正确的记录，常见情形是数字出现在另一条事实里、实体对应错误或模型同时给出两个不相容的答案。队列包含定向抽样，计数仅适用于本次复核样本。

## 需要优先签核的边界案例

- `mce001-full-0-03-coreference/text_oracle`。建议改判为正确。首段明确陈述早班有 16 个预留座位，19 属于下午班。自动提取器仅处理首个片段，漏掉第二句。
- `mce001-full-1-04-paraphrase` 的两个双 Cell 通道。待签核口径为不明确，正确分取 0。两段输出均先答 Python，随后把同一工具同时描述为 Python 脚本和 Go 实现。
- `mce001-full-0-01-implicit_understanding/text_oracle`。暂维持正确。续写明确说 Red Labs 应提交申报，但其附加的受理方表述缺乏事实支持。建议人工优先核对是否接受该回答。

## 暂定指标

| 通道 | 原始自动正确数 | 草稿覆盖后 |
|---|---:|---:|
| BASE | 0/84 | 0/84 |
| TEXT-ORACLE | 50/84 | 51/84 |
| CELL-ORACLE | 20/84 | 20/84 |
| CELL-RESTORED | 13/48 | 13/48 |
| CELL-ORACLE-2CELL | 21/48 | 21/48 |
| CELL-AUTO-2CELL | 17/48 | 17/48 |

CELL-ORACLE 相对 BASE 仍为 +23.8 个百分点，事实级配对 Bootstrap 95% CI 为 [+11.8, +37.8]。同一批恢复题的正确率差仍为 0，路由正确率仍为 35/48。覆盖草稿中，CELL-ORACLE 相对 TEXT-ORACLE 为 -36.9 个百分点，95% CI 为 [-57.5, -15.2]。如第 3 个边界案例被人工改判，TEXT-ORACLE 的正确数会回到 50/84。

逐条 JSONL 中保留 `key`、`category`、`correct` 和审阅理由。人工核对后再记录签核者，应用至新的正式审计产物。当前发布的科学门禁仍等待人工审阅。

[原始审计队列](https://github.com/ArcheLabs/mini-cells/blob/016ab711e781063cbde0f431e61eef82527ccf12/artifacts/experiments/minicells-mvp-evaluation-001/bf8323653e57/extraction_audit.jsonl) · [原始自动指标](https://github.com/ArcheLabs/mini-cells/blob/016ab711e781063cbde0f431e61eef82527ccf12/artifacts/experiments/minicells-mvp-evaluation-001/bf8323653e57/metrics.json)
