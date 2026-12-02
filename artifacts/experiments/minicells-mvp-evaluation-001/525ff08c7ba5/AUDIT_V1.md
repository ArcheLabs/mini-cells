# MCE-001 FAST · 开发集语义审计 v1

审阅覆盖原队列全部 16 条。本文记录用户提供的逐条语义审阅，尚未经过独立双盲复核。原始发布、自动评分和原始轨迹仍以源提交为准。[原始产物](https://github.com/ArcheLabs/mini-cells/tree/a2d911d7dd5ff4b908bb0ef12c3e19d3db38ee37/artifacts/experiments/minicells-mvp-evaluation-001/525ff08c7ba5)

## 审阅结果

| 条件 | 自动提取正确 | 审计覆盖后 |
|---|---:|---:|
| BASE | 0/16 | 0/16 |
| TEXT-ORACLE | 8/16 | 8/16 |
| CELL-ORACLE | 5/16 | 5/16 |
| CELL-RESTORED | 3/8 | 3/8 |
| CELL-ORACLE-2CELL | 8/16 | 9/16 |
| CELL-AUTO-2CELL | 5/16 | 6/16 |

- 16 条中 6 条正确，9 条错误或未答，1 条不明确。8 条 Containment 触发记录中，2 条确认漏判，6 条全文包含的词或数字未支持该题的正确回答。
- 两次确认的漏判来自同一题的两个双 Cell 通道。其第二句直接回答第一项活动。随机抽查的 8 条均与自动提取判定一致。
- 这些是队列内计数。队列包含定向抽样，不能用其直接估计整个数据集的提取器假阴性率或假阳性率。覆盖后的正确率只修正审阅过的记录。
- 自动寻址仍为 11/16。正确路由条件下，审计覆盖后的答案正确率为 6/11。自动组相对显式组的配对差仍为 -18.75 个百分点，事实级 Bootstrap 95% CI 为 [-37.5, 0] 个百分点。
- 单 Cell 对 BASE 的增益保持 +31.25 个百分点。恢复前后的配对提取差为 0。审阅中发现真实数值错误和实体关联错误，也发现目标答案正确但附带错误事实的样本。

## FULL 准备

FULL 继续使用冻结代码、84 道独立题、96 Token 上限和现有单跳 Shared Norm。首 8 题只用于计时门禁，并按协议计入 396 次通道观察。FAST 的人工覆盖层不进入 FULL 评分。FULL 发布后需按该轮队列重新审阅。[冻结数据清单](https://github.com/ArcheLabs/mini-cells/blob/d222faf7d75a30f99ac39ea41950f03a36016ec4/research/projects/continual-learning/experiments/minicells-mvp-evaluation/fixtures/full-manifest.json) · [FULL 的 Kaggle 入口](https://raw.githubusercontent.com/ArcheLabs/mini-cells/e54bf434ae9a76cd12c9696051d3628921c7604f/research/projects/continual-learning/experiments/minicells-mvp-evaluation/kaggle_mce001_full_entry.py)
