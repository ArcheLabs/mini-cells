# MINICELLS-ASSOCIATIVE-RETRIEVAL-002
## 独立冻结留出集验收规范

- **Experiment ID:** `MINICELLS-ASSOCIATIVE-RETRIEVAL-002`
- **Protocol Version:** `v1.0`
- **Status:** PRE-REGISTERED / NOT EXECUTED
- **Execution Platform:** Kaggle Tesla T4
- **Backbone:** MoM 1.3B FP16
- **Purpose:** Independent Holdout Confirmation

---

# 1. 实验目的

本实验用于验证：

已经在 `MINICELLS-ASSOCIATIVE-RETRIEVAL-001` 开发集通过机制验收的两阶段关联检索机制，能否在全新的事实组、实体和关联键上保持有效。

本轮不开发新的 Router，不重新比较评分信号，也不改变已经通过验证的底层计算机制。

只验证以下两项能力：

1. Semantic Retrieval：通过 Shared Read Output Norm 找到正确的第一跳 Cell。
2. Associative Retrieval：从第一跳 Cell 提取显式关联键，找到第二跳 Cell。

本轮的核心问题是：

**在没有见过新实体、新事实和新关联键的情况下，两阶段检索能否正确选择完整的 Cell 集合？**

本轮必须严格区分：

- 第一跳检索能力；
- 关联键提取能力；
- 第二跳检索能力；
- 端到端完整 Cell 集合选择能力；
- 下游候选答案判别能力。

不得使用单一 QA 指标代替检索机制验收。

# 2. 历史基线与源码依据

## 2.1 MINICELLS-ASSOCIATIVE-RETRIEVAL-001

历史实验结果：

| 指标 | Baseline | Proposed | Oracle |
|---|---:|---:|---:|
| 第一跳正确 | 44/48 | 44/48 | 48/48 |
| 双 Cell 完整选择 | 0/24 | 22/24 | 24/24 |
| 单 Cell 完整选择 | 22/24 | 22/24 | 24/24 |
| 单 Cell 多选 | 1/24 | 0/24 | 0/24 |
| 双 Cell 候选答案 Top-1 | 4/24 | 13/24 | 13/24 |
| 单 Cell 候选答案 Top-1 | 5/24 | 5/24 | 5/24 |

关联检索的条件结果：

| 指标 | 结果 |
|---|---:|
| 双 Cell 第一跳正确 | 22/24 |
| 正确入口下关联键提取 | 22/22 |
| 正确入口下第二跳找回 | 22/22 |

历史实验的核心结论：

- 第一跳继续使用 Shared Read Output Norm。
- 第二跳通过显式实体键和类型化关系进行精确查找。
- 正确入口条件下，关联键提取与第二跳找回均为 100%。
- 端到端双 Cell 完整选择为 22/24。
- 候选答案改善不能替代 Cell 集合选择指标。

历史状态：

- Engineering: PASS
- Functional: DEVELOPMENT_MECHANISM_PASS
- Scientific: DEVELOPMENT_ONLY

因此，001 仅作为开发集机制证据，不能被视为独立泛化验收。

## 2.2 必须保留的历史版本信息

历史实验产物提交：

`95096902efd161f83ae108564464576d65af346f`

历史 decision.json 中记录的实际源码提交：

`c9e79c2146977f738927c40eba8cc100cbb26fbb`

历史 Wheel SHA256：

`a4c5080faf918cba23ddea35ed1a1961e1eeaf3a4dc8593a96cb804e5f6bcee6`

历史 `script_version_id` 为 null。

002 必须修复这个版本追溯问题，不能继续允许空的执行版本标识。

参考源码：

- [ASSOCIATIVE-RETRIEVAL-001.md](https://github.com/ArcheLabs/mini-cells/blob/c9e79c2146977f738927c40eba8cc100cbb26fbb/research/projects/continual-learning/experiments/minicells-next-stage/ASSOCIATIVE-RETRIEVAL-001.md)
- [associative_retrieval.py](https://github.com/ArcheLabs/mini-cells/blob/c9e79c2146977f738927c40eba8cc100cbb26fbb/research/projects/continual-learning/experiments/minicells-next-stage/associative_retrieval.py)
- [kaggle_associative_retrieval.py](https://github.com/ArcheLabs/mini-cells/blob/c9e79c2146977f738927c40eba8cc100cbb26fbb/research/projects/continual-learning/experiments/minicells-next-stage/kaggle_associative_retrieval.py)
- [multicell_generalization.py](https://github.com/ArcheLabs/mini-cells/blob/c9e79c2146977f738927c40eba8cc100cbb26fbb/research/projects/continual-learning/experiments/minicells-next-stage/multicell_generalization.py)

# 3. 冻结的技术方案

## 3.1 第一跳：Shared Read Output Norm

固定使用：

`shared_read_output_norm`

评分定义：

\[
S_i=\operatorname{Mean}\left(\|Y_i^{shared}\|_2\right)
\]

执行要求：

1. 所有候选 Cell 参与同一次联合读取。
2. 所有 Cell 接收相同的 Query Hidden State。
3. 每个 Cell 保持独立 Recurrent State。
4. 使用原生 Shared Bank Read 输出。
5. 使用现有 Hierarchical Equal Fusion。
6. 在相同联合执行环境中取得每个 Cell 的 Shared Read Norm。
7. 按照分数从高到低排序。

第一跳：

\[
C_1=\operatorname{argmax}_{C_i}S_i
\]

禁止：

- 改回 Routed Relative Residual 作为主评分。
- 使用 Shared Output Norm 的独立 Cell 执行轨迹。
- 修改 Shared Norm 的定义。
- 修改 Hierarchical Equal Fusion 的位置。
- 根据本次留出集重新调整评分权重。
- 使用答案标签辅助第一跳排序。

Shared Norm 是冻结的第一跳基线，不属于本轮实验变量。

## 3.2 第二跳：Explicit Associative Retrieval

固定使用历史类型化关系路径：

\[
\text{uses\_relay}
\rightarrow
\text{morning\_signal\_color}
\]

执行过程：

1. 从第一跳 Cell 中提取 Query 对应的关联实体。
2. 获取唯一的显式关联键。
3. 根据关联键和目标关系类型查询关联索引。
4. 找到唯一的第二跳 Cell。
5. 将第一跳和第二跳 Cell 作为联合读取集合。

形式化表示：

\[
k=Extract(C_1,q,r_{out})
\]

\[
C_2=Lookup(k,r_{in})
\]

最终：

\[
Selected(q)=\{C_1,C_2\}
\]

单 Cell 查询：

\[
Selected(q)=\{C_1\}
\]

如果关联键缺失、关联键不唯一或目标 Cell 不唯一：

- 保留第一跳 Cell；
- 记录具体失败原因；
- 不允许使用 Gold Cell 补救；
- 不允许隐式回退到 Oracle。

这些情况均计入关联检索失败。

## 3.3 关联索引的权限边界

允许使用：

- 所有已写入 Cell 的事实文本；
- 由事实文本构建的关系索引；
- 第一跳 Cell；
- Query 中的实体标识和目标关系类型。

禁止使用：

- Gold Cell ID；
- Gold Answer；
- Gold Association Key；
- Candidate Answer；
- Query 的标注类别；
- 人工提供的第二跳 Cell。

关联索引可以扫描所有事实文本，但只允许使用类型化关系与关联键确定目标 Cell。

例如，索引可以知道：

`relay-X7 emits a cyan signal`

但路由只使用：

`relay-X7 → target Cell ID`

不得读取答案颜色来决定选择哪个 Cell。

Gold Annotation 必须与 Runtime Selection 输入分离。

# 4. 独立留出集设计

本轮建立两个独立数据类别。

## 4.1 A 类：新实体与新事实

<badge>PRIMARY ACCEPTANCE</badge>

这是正式泛化验收数据集。

规模：

- 60 个独立 Fact Groups。
- 60 道 Single-cell Queries。
- 60 道 Dual-cell Queries。
- 合计 120 道 Query。

每个 Group 包含：

- 5 个候选 Cell；
- 1 个 Single-cell 查询；
- 1 个 Dual-cell 查询；
- 全新实体；
- 全新关联键；
- 全新事实内容；
- 全新答案分配。

每个 Group 中：

| Cell 类型 | 内容 |
|---|---|
| Target Entry | 第一跳事实 |
| Target Relation | 第二跳事实 |
| Foil Entry | 干扰入口事实 |
| Foil Relation | 干扰关联事实 |
| Distractor | 无关事实 |

继续采用已验证的关系模板：

第一跳事实：

`Field station {subject} uses relay {key}. Its inspection stripe is {marker}.`

第二跳事实：

`Relay {key} emits a {answer} signal in the morning report.`

干扰事实继续保持相同的已知关系结构，但使用独立的实体和关联键。

Single-cell Query 使用已知的 Inspection Stripe 模板。

Dual-cell Query 使用已知的 Relay Morning Signal 模板。

本轮允许保留已知 Query 和 Fact 模板，因为本轮目标是验证新实体、新事实和新关联键上的机制泛化，不是自然语言关系模板泛化。

## 4.2 B 类：不透明随机 ID 与命名鲁棒性

<badge>ROBUSTNESS CHECK</badge>

规模：

- 30 个独立 Fact Groups。
- 30 道 Single-cell Queries。
- 30 道 Dual-cell Queries。
- 合计 60 道 Query。

关系结构与 A 类一致，但实体标识必须使用随机、不透明的 ID。

例如：

`q7m-4vx-9pk`

要求：

1. ID 不包含 station、relay、target、foil 等语义信息。
2. ID 不包含 Cell 标签。
3. ID 不包含事实角色。
4. ID 与答案颜色没有任何编码关系。
5. 每个 Group 独立生成实体和关联键。
6. 随机打乱 A-E Cell 标签与事实角色的映射。
7. 随机打乱事实写入顺序。

ID 必须满足当前解析器支持的标识符语法，但不能依靠 ID 的语义推测关系。

B 类用于验证系统是否真正依赖显式关系，而不是实体命名习惯。

## 4.3 数据规模与随机种子

固定数据规模：

| 数据集 | Groups | Single | Dual |
|---|---:|---:|---:|
| A | 60 | 60 | 60 |
| B | 30 | 30 | 30 |
| Total | 90 | 90 | 90 |

使用三个独立确定性随机种子。

A 类：

- 804271
- 804287
- 804313

每个 Seed 生成 20 个 Group。

B 类：

- 804329
- 804337
- 804357

每个 Seed 生成 10 个 Group。

不得使用 001 或 MULTICELL-GENERALIZATION-001 已经使用的随机种子。

所有生成结果必须可通过固定种子和固定 Generator 版本复现。

## 4.4 答案候选

每道 Query 使用四个候选答案。

要求：

- 所有候选答案非空；
- 所有候选答案均为单 Token；
- 所有候选答案 Token 长度相同；
- Gold Answer 必须属于候选集合；
- Candidate 集合在不同 Lane 中完全相同；
- 答案值不能参与 Cell 选择。

候选词汇必须排除此前 Fixture 使用过的：

`red, green, blue, yellow, black, white, pink, orange`

从预先固定的候选词表中选择符合当前 Tokenizer 条件的新值。

Tokenization Preflight 必须在执行前完成。

不得根据候选答案得分调整词汇表。

# 5. 数据独立性与防泄漏

这是本轮验收的强制门禁。

## 5.1 独立性要求

新 Fixture 不得复用：

- 001 Development Fixture；
- MULTICELL-GENERALIZATION-001 Development Fixture；
- MULTICELL-GENERALIZATION-001 Holdout Fixture；
- 其他已经用于评分调参的事实组；
- 历史实体 ID；
- 历史关联键；
- 历史事实内容；
- 历史答案分配。

允许复用固定关系模板和 Query 模板，这是本轮预先声明的实验范围。

## 5.2 Fixture 隔离

必须分开保存：

`holdout_runtime_fixture.json`

包含：

- Group ID；
- Cell 标签；
- Facts；
- Query ID；
- Query Prompt；
- Candidate Options。

不包含：

- Gold Cell Set；
- Expected First Cell；
- Expected Second Cell；
- Gold Association Key；
- Gold Answer。

另行保存：

`holdout_annotations.json`

包含全部 Gold 标注。

Runtime Selection 函数不得接收 Annotation 对象。

Oracle Lane 只能在 Proposed 和 Baseline 选择结果已经产生后，由独立 Evaluation 层读取 Annotation。

## 5.3 泄漏检查

执行前必须验证：

- A 与 B 之间没有实体 ID 冲突；
- 不同 Group 之间没有实体 ID 冲突；
- 不同 Group 之间没有关联键冲突；
- A/B 与历史 Fixture 不存在实体、关联键和事实内容重复；
- Cell 标签与事实角色没有固定映射；
- 答案值与 Cell 标签之间没有固定映射；
- Candidate Answer 不进入 Router 输入；
- Gold Annotation 不进入 Router 输入。

如果 Fixture 检查失败：

`DATASET_INVALID`

不得开始 GPU 验收。

# 6. 实验对照组

保留三个 Lane。

| Lane | 执行方式 |
|---|---|
| Baseline | 原有 Shared Norm Ranking + 冻结的 Top-2 Gap 规则 |
| Proposed | Shared Norm 第一跳 + 显式关联键第二跳 |
| Oracle | 使用 Gold Cell Set，仅作为上限对照 |

## 6.1 Baseline

固定使用 001 的参数：

\[
Gap=0.00011653267697808038
\]

选择规则：

- Top-1 与 Top-2 的相对分差满足历史规则时选择两个；
- 否则只选择 Top-1；
- 最大选择数量为 2。

不得重新校准该 Gap。

## 6.2 Proposed

完全按照第 3 节的冻结两阶段机制执行。

不增加新的评分信号，不引入新的学习参数。

## 6.3 Oracle

Oracle 仅用于：

- 计算正确 Cell 集合的理论上限；
- 评估正确 Cell 组合下的 Candidate Log Probability；
- 判断下游 QA 是否存在独立瓶颈。

Oracle 不得向 Proposed 提供任何信息。

# 7. 核心验收指标

所有指标必须同时报告原始计数、分母和比例。

## 7.1 First-hop Recall

对于 Single-cell：

\[
R_{single}=
\frac{\text{正确入口排第一的 Single Queries}}
{60}
\]

对于 Dual-cell：

\[
R_{dual}=
\frac{\text{正确入口排第一的 Dual Queries}}
{60}
\]

Dual-cell 的第一跳定义为明确标注的 Entry Cell，而不是两个 Gold Cell 中任意一个。

## 7.2 Association Key Accuracy

仅在第一跳正确的 Dual Queries 中计算：

\[
A_{key}=
\frac{\text{正确提取唯一关联键的数量}}
{\text{第一跳正确的 Dual Queries}}
\]

Missing、Ambiguous、Incorrect 均计为失败。

## 7.3 Conditional Second-hop Recall

分母同样限定为第一跳正确的 Dual Queries：

\[
R_{second}=
\frac{\text{成功选中正确第二跳 Cell 的数量}}
{\text{第一跳正确的 Dual Queries}}
\]

必须报告：

- 关联键正确率；
- 第二跳实际找回率；
- 关联键缺失；
- 关联键歧义；
- 目标 Cell 缺失；
- 目标 Cell 歧义。

不得只报告 100% 之类的条件比例而隐藏分母。

## 7.4 Single Exact Cell-set Accuracy

\[
A_{single}=
\frac{|Selected(q)=Gold(q)|}
{60}
\]

## 7.5 Dual Exact Cell-set Accuracy

\[
A_{dual}=
\frac{|Selected(q)=Gold(q)|}
{60}
\]

这是本轮最重要的端到端检索指标。

它同时要求：

- 第一跳正确；
- 关联键正确；
- 第二跳正确；
- 不引入额外 Cell。

## 7.6 Over-expansion

Single-cell：

\[
O_{single}=
\frac{\#\{q:|Selected(q)|>1\}}{60}
\]

Dual-cell：

\[
O_{dual}=
\frac{\#\{q:Selected(q)\setminus Gold(q)\neq\emptyset\}}{60}
\]

另外报告：

\[
ExtraCells=
\frac{\sum_q |Selected(q)\setminus Gold(q)|}
{N_{queries}}
\]

## 7.7 Miss Rate

Query-level Miss：

\[
M_q=
\frac{\#\{q:Gold(q)\setminus Selected(q)\neq\emptyset\}}
{N_{queries}}
\]

Cell-level Miss：

\[
M_c=
\frac{\sum_q |Gold(q)\setminus Selected(q)|}
{\sum_q |Gold(q)|}
\]

必须区分漏掉第二跳与错误选择第一跳。

# 8. 预注册通过门槛

A 类为主要正式验收，B 类为独立鲁棒性门禁。

## 8.1 A 类正式门槛

| 指标 | 最低要求 | 对应计数 |
|---|---:|---:|
| Single Exact Cell-set | ≥90% | ≥54/60 |
| Single Over-expansion | 0% | 0/60 |
| Dual First-hop Recall | ≥90% | ≥54/60 |
| Conditional Key Accuracy | ≥95% | 按实际分母计算 |
| Conditional Second-hop Recall | ≥95% | 按实际分母计算 |
| Dual Exact Cell-set | ≥85% | ≥51/60 |
| Dual Over-expansion Query Rate | ≤5% | ≤3/60 |

同时要求：

1. Proposed 第一跳排序与 Baseline 使用相同的 Shared Norm 排名结果。
2. Proposed Single Exact 不低于 Baseline。
3. Proposed Dual Exact 不低于 Baseline。
4. 不允许 Oracle 信息泄漏。
5. 数据完整性和工程门禁全部通过。

上述条件必须全部满足。

特别说明：

- Conditional 指标的分母是实际第一跳正确的 Dual Queries。
- End-to-end Dual Exact 的分母始终是全部 60 道 Dual Queries。
- 不能只使用条件成功率代替端到端成功率。

这些门槛与 001 已观测到的 91.7% 双 Cell 完整选择率和 91.7% 单 Cell 完整选择率相容，同时为新实体带来的自然波动留出有限空间。

## 8.2 B 类鲁棒性门槛

| 指标 | 最低要求 |
|---|---:|
| Single Exact Cell-set | ≥85% |
| Single Over-expansion | 0% |
| Dual First-hop Recall | ≥85% |
| Conditional Key Accuracy | ≥90% |
| Conditional Second-hop Recall | ≥90% |
| Dual Exact Cell-set | ≥80% |
| Dual Over-expansion Query Rate | ≤5% |

同时要求 Proposed Single 和 Dual Exact 均不低于 Baseline。

B 类必须单独判定，不得与 A 类合并后计算总平均值。

## 8.3 最终状态

| A 类 | B 类 | 最终状态 |
|---|---|---|
| PASS | PASS | PASS |
| PASS | FAIL | PARTIAL_PASS |
| FAIL | 任意 | FAIL |
| 工程失败或数据无效 | 任意 | INCONCLUSIVE |

`PARTIAL_PASS` 仅允许声明 A 类已通过，不能声称不透明 ID 鲁棒性通过。

# 9. Candidate QA：次要诊断

Candidate Log Probability 继续保留。

对于每道 Query，分别执行：

- Baseline Cell Set；
- Proposed Cell Set；
- Oracle Cell Set。

判定方式：

\[
Margin=
\log P(Gold)
-
\max_{a\neq Gold}\log P(a)
\]

只有：

\[
Margin>0
\]

才计为 Candidate Top-1 正确。

必须报告：

- Candidate Top-1；
- Mean Candidate Margin；
- 每个候选答案的 Log Probability；
- 每个候选答案的 Token Log Probability；
- Single / Dual 分组；
- Baseline / Proposed / Oracle 对照。

需要计算：

- Proposed − Baseline；
- Proposed − Oracle；
- Oracle − Baseline。

使用 Group-paired Bootstrap 计算 95% CI，建议 2,000 次重采样，并记录 Bootstrap Seed。

**Candidate Top-1 不属于本轮 Cell 检索的通过门槛。**

如果正确 Cell 集合选择通过，而 Candidate QA 表现不佳，应将问题登记为独立的回答能力限制，不能反向修改本轮检索判定。

## Free Generation

自由生成严格 Exact Match 不属于本轮通过门槛。

可以不运行。

如果运行，必须单独报告原始严格 EM，不能与 Candidate Log Probability 混合，也不能用生成失败否定 Cell 检索结果。

# 10. 明确排除的研究范围

以下内容不属于 002：

1. No-answer Detection。
2. Abstention / Rejection。
3. 拒绝率与无答案识别准确率。
4. Shared Norm 与 Routed Residual 的重新比较。
5. 新评分信号研究。
6. 新 Cardinality Router。
7. 学习型关联 Router。
8. 任意自然语言关系解析。
9. 三跳及以上的多跳检索。
10. 大规模 Cell Bank 容量扩展。

原因：

原始模型即使面对无法从记忆中获得答案的 Query，也仍然会读取 State 并继续计算。

因此，无答案并不意味着应该拒绝读取 State。本轮不人为增加这种拒绝行为。

另外，当前关联机制验证的是显式实体键与已知关系模板，不应将其包装成通用自然语言多跳推理。

# 11. 统计报告要求

所有主要指标必须提供：

- 原始成功数；
- 原始失败数；
- 分母；
- 比例；
- 95% Confidence Interval。

使用 Group-level Stratified Bootstrap：

- A/B 分开计算；
- 在每个 Seed 内按 Group 有放回抽样；
- 每个 Group 的 Single 和 Dual Query 必须一起抽取；
- 不得把同一个 Group 内的两个 Query 当作完全独立的样本。

建议 2,000 次 Bootstrap。

Bootstrap 仅用于表达不确定性，不替代预注册的点估计门槛。

同时报告每个 Seed 的独立结果，防止整体指标掩盖某个 Seed 的失败。

# 12. T4 执行要求

## 12.1 运行环境

固定：

- 单张 NVIDIA Tesla T4；
- Compute Capability 7.5；
- MoM 1.3B FP16；
- Full-State Cell；
- 原生 Shared Read；
- Joint FusionReader；
- Hierarchical Equal Fusion；
- 现有 Native FLA 路径。

模型必须处于冻结状态。

不允许训练、微调或更新 Backbone 权重。

## 12.2 执行流程

1. 检查 GPU 型号、UUID 和 Compute Capability。
2. 检查模型与 Tokenizer Fingerprint。
3. 检查候选答案 Tokenization。
4. 生成 A/B Fixture。
5. 完成数据独立性和完整性检查。
6. 生成 Fixture SHA256。
7. 固定 Baseline Gap 和所有协议参数。
8. 保存 `protocol_identity.json`。
9. 运行 CPU 单元测试。
10. 构建 Wheel 并记录 SHA256。
11. 验证实际源码 Commit。
12. 验证 Kaggle Script Version ID 非空。
13. 开始正式 T4 执行。
14. 逐 Group 写入 Cell、计算 Ranking、执行两阶段选择。
15. 执行 Baseline、Proposed、Oracle Candidate Scoring。
16. 检查 Cell State 未发生修改。
17. 汇总指标与 Bootstrap。
18. 生成 Decision、Report、Manifest。
19. 发布 GitHub。
20. 重新核验远端 Commit 与产物哈希。

正式运行应有明确的总时间限制，例如 6 小时。

如果超时，不得减少留出题数量后继续宣称完成验收。

## 12.3 状态隔离

每个 Group 必须创建独立的 5 个 Cell。

所有 Lane 使用同一组已提交的 Cell State。

查询和评分不能修改持久化 Cell。

执行前后检查：

`cell_signature(runtime)`

必须完全一致。

# 13. 代码组织与修改边界

建议新增：

```text
research/projects/continual-learning/experiments/minicells-next-stage/
    ASSOCIATIVE-RETRIEVAL-002-ACCEPTANCE.md
    associative_retrieval_002.py
    kaggle_associative_retrieval_002.py
    test_associative_retrieval_002.py
```

产物目录：

```text
artifacts/experiments/
    minicells-associative-retrieval-002/
        <run_id>/
```

禁止修改：

- MoM Backbone；
- Native FLA Kernel；
- FusionReader 的数学语义；
- SharedNorm 定义；
- Full-State 写入与恢复；
- MiniCells 持久化结构；
- Python SDK 公共接口；
- 当前 MVP 默认选择策略。

002 是独立验收实验，不是产品代码重构。

如必须修改上述核心实现才能运行，应停止并报告具体原因，不得顺带改变架构。

# 14. 单元测试

至少覆盖：

| 测试 | 预期结果 |
|---|---|
| A 类新实体解析 | PASS |
| B 类不透明 ID 解析 | PASS |
| 单 Cell 路由 | 只选择入口 Cell |
| 双 Cell 正确关联键 | 找到唯一第二跳 |
| 关联键缺失 | 只保留第一跳并记录失败 |
| 关联键歧义 | 只保留第一跳并记录失败 |
| 目标 Cell 歧义 | 只保留第一跳并记录失败 |
| 错误入口 | 不得使用 Gold Entry 修正 |
| 关系类型不匹配 | 不得错误关联 |
| Cell 标签随机置换 | 不影响正确关系解析 |
| Candidate 不进入 Router | PASS |
| Annotation 不进入 Router | PASS |
| Fixture 确定性 | 相同 Seed 产生相同 Hash |
| Group 间 ID 唯一 | PASS |
| Cell State 不变 | PASS |
| Candidate Tokenization | 所有候选等长且满足单 Token 条件 |

还应测试关联索引不能因为相同 Entity ID、不同关系类型而错误地返回目标 Cell。

# 15. 版本与产物追溯

这是本轮强制加强的部分。

001 的：

`script_version_id = null`

在 002 中不再允许。

必须记录：

| 字段 | 要求 |
|---|---|
| source_commit | 非空、40 位 Git SHA |
| script_version_id | 非空、不可变的 Kaggle Notebook Version ID |
| execution_bundle_sha256 | 非空 |
| experiment_script_sha256 | 非空 |
| dataset_generator_sha256 | 非空 |
| wheel_sha256 | 非空 |
| model_fingerprint | 非空 |
| tokenizer_fingerprint | 非空 |
| config_sha256 | 非空 |
| A_fixture_sha256 | 非空 |
| B_fixture_sha256 | 非空 |
| annotations_sha256 | 非空 |
| environment | 完整记录 |
| publication_branch | 非空 |

`script_version_id` 不得使用随机 Run ID 替代。

如果 Kaggle 环境没有自动提供版本 ID，必须在运行前从 Notebook 的不可变版本元数据中取得，并明确传入。

如果仍然无法获得，停止正式验收。

不得写入 null 后继续运行。

## Commit 区分

必须明确区分：

- `source_commit`：实际运行的源码 Commit。
- `artifact_publication_commit`：发布验收产物的 GitHub Commit。

两者不能混为一谈。

由于 Git Commit SHA 依赖提交内容，不能要求一个 Commit 在自己的文件中写入自己的 SHA。发布 Commit 应由远端验证结果单独回传。

# 16. 必须发布的实验产物

```text
decision.json
result.json
report.md
manifest.json

protocol_identity.json
environment.json
tokenizer_preflight.json
fixture_manifest.json

holdout_runtime_fixture.json
holdout_annotations.json
holdout_rows.jsonl

metrics.json
baseline_policy.json

cpu-tests.log
execution.log
```

如果需要额外调试数据，可以增加文件，但不能缺少以上核心产物。

## 16.1 holdout_rows.jsonl

每道 Query 一条记录，至少包含：

```json
{
  "query_id": "...",
  "group_id": "...",
  "dataset_class": "A",
  "seed": 804271,
  "query_type": "dual",

  "ranked_cells": [],
  "shared_scores": {},

  "baseline_selected": [],
  "proposed_selected": [],
  "oracle_selected": [],

  "entry_cell": "...",
  "extracted_association_key": "...",
  "association_status": "...",
  "second_hop_cell": "...",

  "gold_cell_set": [],
  "gold_association_key": "...",
  "gold_answer": "...",

  "candidate_scores": {}
}
```

注意：

Gold 字段可以存在于最终评估记录，但必须在选择完成后由 Evaluator 合并。

不得在执行过程中把完整记录对象直接传入 Router。

## 16.2 metrics.json

至少包括：

```json
{
  "A": {
    "single": {},
    "dual": {},
    "association": {},
    "over_expansion": {},
    "miss": {},
    "candidate_qa": {},
    "confidence_intervals": {},
    "by_seed": {}
  },
  "B": {
    "single": {},
    "dual": {},
    "association": {},
    "over_expansion": {},
    "miss": {},
    "candidate_qa": {},
    "confidence_intervals": {},
    "by_seed": {}
  },
  "paired_transitions": {},
  "gate_results": {}
}
```

## 16.3 decision.json

建议格式：

```json
{
  "format": "minicells.associative-retrieval-002.v1",
  "experiment": "MINICELLS-ASSOCIATIVE-RETRIEVAL-002",

  "status": "INCONCLUSIVE",
  "engineering_status": "NOT_EVALUATED",
  "functional_status": "NOT_EVALUATED",

  "scientific_status": "LIMITED_SCOPE_HOLDOUT_EVIDENCE",

  "source_commit": "...",
  "script_version_id": "...",
  "execution_bundle_sha256": "...",
  "wheel_sha256": "...",

  "model_fingerprint": "...",
  "tokenizer_fingerprint": "...",

  "A_fixture_sha256": "...",
  "B_fixture_sha256": "...",
  "annotations_sha256": "...",

  "A_status": "NOT_EVALUATED",
  "B_status": "NOT_EVALUATED",

  "next_action": "..."
}
```

实际运行后必须填写所有字段，不得保留上述占位值。

# 17. 验收报告结构

`report.md` 必须按以下顺序组织：

1. Executive Summary
2. Experiment Identity
3. Dataset Independence
4. Model and Environment
5. Frozen Retrieval Protocol
6. A Dataset Results
7. B Dataset Results
8. First-hop Analysis
9. Association Key Analysis
10. Second-hop Analysis
11. Exact Cell-set Accuracy
12. Over-expansion and Miss Analysis
13. Candidate QA
14. Per-seed Results
15. Confidence Intervals
16. Gate Results
17. Limitations
18. Final Decision

特别要求：

不要只给出总体成功率。

必须同时给出：

- 第一跳正确数；
- 正确入口条件下关联键正确数；
- 正确入口条件下第二跳找回数；
- 端到端双 Cell 完整选择数；
- 单 Cell 完整选择数；
- 单 Cell 多选数。

# 18. 最终结论的边界

如果 A、B 全部通过，本轮最多可以支持以下结论：

> Shared Read Output Norm 与显式关联键驱动的两阶段检索机制，在 MoM 1.3B、五个候选 Cell、已知类型化关系模板下，通过了独立新实体、新事实、新关联键及不透明实体 ID 的冻结留出验收。

不能据此声称：

- 已经解决任意自然语言多跳推理；
- 已经支持任意关系类型；
- 已经支持三跳以上关联；
- 已经解决大规模 Cell Bank 检索；
- 已经解决最终自由生成；
- 已经通过所有意义上的泛化门禁。

关系模板之外的自然语言泛化，应当作为后续独立实验。

# 19. Codex 实施步骤

按以下顺序执行，不得跳步。

### Step 1：源码核验

重新核对 001 的实际源码、Baseline Gap、Shared Norm、RelationIndex 和 Kaggle 发布逻辑。

确认本规范与实际代码一致。

### Step 2：新增实验文件

新增：

- `associative_retrieval_002.py`
- `kaggle_associative_retrieval_002.py`
- `test_associative_retrieval_002.py`

不修改核心 Runtime。

### Step 3：生成独立 Fixture

实现 A/B 数据生成器。

完成独立性、唯一性、Tokenization 和关系完整性检查。

冻结 Fixture Hash。

### Step 4：实现隔离的 Evaluator

确保 Router 只接收：

- Query；
- 第一跳排序；
- Fact-derived Relation Index。

Annotation 只允许在选择完成后进入 Evaluator。

### Step 5：CPU Preflight

运行全部单元测试。

验证：

- A/B ID；
- 关联键；
- 关系类型；
- 单跳与双跳；
- 失败回退；
- Fixture Hash；
- State Isolation。

全部通过后才能进入 Kaggle。

### Step 6：冻结版本

固定：

- Source Commit；
- Kaggle Script Version ID；
- Wheel；
- 模型；
- Tokenizer；
- 配置；
- A/B Fixture；
- Annotation。

不得在正式运行之后改变任何参数。

### Step 7：T4 正式执行

单张 Tesla T4。

执行完整 180 道 Query。

不得缩减数据集。

### Step 8：自动判定

按照第 8 节的预注册门槛计算 A/B 状态。

不允许人工修改结果或阈值。

### Step 9：发布与核验

发布全部产物。

重新读取远端 Decision、Metrics、Report 和 Manifest。

验证文件 SHA256 与发布 Commit。

### Step 10：返回验收结果

向项目负责人报告：

- 远端 Commit；
- Source Commit；
- Kaggle Script Version ID；
- Wheel SHA256；
- A/B Fixture Hash；
- Engineering Status；
- A/B Functional Status；
- 每项门禁结果；
- 最终下一步建议。

# 20. 停止条件

遇到以下情况必须停止正式验收：

1. 模型 Fingerprint 与冻结版本不一致。
2. Tokenizer 不一致。
3. Fixture Hash 不一致。
4. 发现历史数据重复。
5. Gold Annotation 进入 Router。
6. Shared Norm 执行路径发生改变。
7. RelationIndex 使用 Gold Key 或 Gold Cell。
8. 发现 Cell State 被查询修改。
9. Kaggle Script Version ID 缺失。
10. T4 环境不符合要求。
11. 正式数据数量不完整。
12. 产物 Hash 无法验证。

工程失败必须记录为 `ENGINEERING_FAIL`，不能伪装成算法失败。

数据集无效必须记录为 `DATASET_INVALID`，不能继续计算科学结论。

未完整执行不得标记为 PASS。

---

# 最终验收原则

002 不是新 Router 开发项目。

它是对 001 已经通过开发集机制验收的两阶段检索方案进行独立冻结留出验证。

本轮只回答一个问题：

**当实体、事实和关联键全部发生变化，但关系机制保持不变时，MiniCells 是否仍然能够先找到正确的入口 Cell，再通过显式关联键找到正确的第二跳，并完整选择所需的记忆集合？**

只有这个问题得到独立留出集支持，我们才能将当前两阶段关联检索从开发集机制成果升级为具有独立泛化证据的基础能力。

**冻结机制，冻结规则，冻结数据，最后才运行验收。**
