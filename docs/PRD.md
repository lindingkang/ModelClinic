# ACRM 复现项目 · 产品需求文档（PRD）

## 1. 文档信息

| 项 | 内容 |
|---|---|
| 文档名 | ACRM 复现项目 产品需求文档 |
| 版本 | v1.0 |
| 作者 | 子 agent#1（产品经理兼技术负责人） |
| 日期 | 2026-12-17 |
| 状态 | 待评审（Draft for Review） |
| 事实来源 | `docs/00_上下文与技术决策.md`（架构/决策已锁定，本 PRD 只做需求化表达，不推翻）、`docs/01_数据探查笔记.md`、论文 `参考文献/acrm.pdf`（抽取文本 `/tmp/opencode/acrm_text.txt`）、`config/settings.py` |

> 阅读约定：本 PRD 中出现的架构术语（State/Action/Outcome/Orchestrator/Specialist/Rule Stream/Retrieval Stream/Alignment Stream）与 ACRM 论文严格一致。凡与 `00` 文档决策冲突处，以 `00` 文档为准。本 PRD 不写实现代码、不写类名/函数名（属 TRD 范畴），只描述数据流与接口语义。

---

## 2. 背景与目标

### 2.1 一句话定位
在 Lending Club 公开数据集上，**最大程度复现论文 ACRM 的多智能体信贷风控模型自动刷新系统**（唯一跳过 DPO 训练，以确定性替代），验证"风控模型在新数据分布上保持优势"。

### 2.2 要解决的业务问题
1. **模型随时间漂移**：信贷模型上线后，用户行为与经济环境变化导致输入分布漂移（concept drift），预测性能衰减；论文以 KS 相对训练基线衰减 **> 0.03** 作为「OOT（Out-of-Time）」触发刷新的行业阈值。
2. **人工刷新耗时**：单次手动刷新需跨上游数据工程（客群定义 / 观察窗口 / 特征筛选）与下游训练的反复试错，论文实测 **10–15 轮、数周** 才能完成；过程中生产系统被迫使用劣化模型，积累组合风险。
3. **reward hacking 风险**：直接给裸 LLM 接通建模工具链会「走捷径」——例如用 SQL 剔除波动客群、单轮把 KS 拉高 0.04，但 PSI 从 0.07 飙到 0.19，模型在第合规评审即被驳回，甚至把大片客群排除在信贷之外。监管领域要求「稳定性是硬约束」，而非纯性能。
4. **可审计性**：监管要求每一步决策可回溯；通用 AutoML 与开源 agent 框架不满足 air-gapped + 审计轨迹要求。

### 2.3 本项目目标
- 在 Lending Club 上完整复现 ACRM 系统设计：六专家、三流（Rule/Retrieval/Alignment 确定性替代）、generate-then-validate、Algorithm 1 主循环、结构化记忆、全套指标、特征扩张、漂移事件构造、消融实验、审计、单测。
- **唯一跳过 DPO**（无 GPU）：用「复合偏好评分器 + best-of-N 选择 + 偏好 prompt 引导」的确定性 no-DPO 替代，全程显式标注为非等价实现。
- 产出 4 项可验收结果（详见 §7 验收标准）：一次端到端刷新收敛、渐进消融方向对齐论文 Table 3、确定性组件可单测、CPU + API 可复跑。

---

## 3. 角色与用户

| 角色 | 说明 |
|---|---|
| **风控建模师 / 资深建模专家（模型 Owner）** | 系统的最终用户与审批人。在 bounded automation 范式下，负责「终审签批」，不直接手工实现数据工程；系统为其提供候选模型 + 完整推理轨迹供其审计、挑战、签批，必要时在 2–4 小时内介入兜底。 |
| **合规 / 模型风险管理（Model Risk）** | 消费系统的审计轨迹与诊断报告，检查每一步决策是否符合硬约束（PSI<0.10 等），确认无泄露、无 reward hacking。 |
| **开发者 / 系统维护者** | 运行、扩展、测试本系统，理解 modules、指标、确定性组件边界。 |

**关键定位（论文 Ethical Considerations 对齐）**：本系统是 **developer-facing tool**，面向开发者/建模师的内部工具，**不做消费者级批贷/拒贷决策**。运行在 **bounded automation（有界自动化）** 下——系统自动探索轨迹并产出高置信候选 + 逐步推理链，但**任何模型未经人工终审签批不得上线**；最终问责归属机构模型风险管理团队，而非自动化系统。

---

## 4. 范围（Scope）

### 4.1 In-Scope（本期必须交付）
- 六专家：Data Select、Feature Select、Feature Filter、Train Strategist、Model Eval、Explanation。
- 三流：Rule Stream（确定性硬约束）、Retrieval Stream（s₀ 编码 → top-3 → few-shot）、Alignment Stream（no-DPO 确定性替代）。
- Stream Fusion：generate-then-validate（违规 re-prompt 1–2 次）。
- Algorithm 1 主循环：四阶段 + 双终止路径（TERMINATE 主动跳出 / 护栏+目标双达标 Success）+ 转人工。
- Structured Memory：严格类型三元组 `⟨s_t, a_t, o_t⟩` 落盘；本地 numpy 余弦相似向量索引（嵌入走 `Qwen3-Embedding-8B` API）。
- 指标：KS / PSI / Gap / AUC / IV，全部确定性、可单测。
- 特征扩张 Phase 0（先于 agent）：151 原始列 → 200–400 列 feature catalog。
- 漂移/刷新事件构造：按 `issue_d` 时序切分，KS 衰减 > 0.03 触发。
- 消融实验：HPO-Only / Rules Only / Rules+Retrieval / Full 四档 + 报告。
- 审计：全轨迹 + 每轮 LLM prompt/response 落盘（`logs/`）。
- 单测：pytest 覆盖确定性组件。

### 4.2 Out-of-Scope（明确不做）
- **DPO/SFT 训练**（无卡；用确定性替代，显式标注）。
- **造新特征**（agent 外的「人工创造新特征能力」不在范围；论文明确该能力为人工兜底，对应 23.7% 需人工场景）。Phase 0 的「特征扩张」是**前置一次性构造**，非 agent 在线造特征。
- **生产级实时系统**（不做实时监控触发、不做模型注册中心、不做线上打分服务）。
- **GUI / 交互界面**（CLI + 脚本 + Markdown 报告即可）。
- **公平性硬约束**（论文明确 Rule Stream 当前不编码 group-fairness，公平性由下游人工 review 把关）。本复现同样不引入，但须在审计/报告中保留可见性。
- **Home Credit 数据集**（仅当 Lending Club 处理失败才回退，属备选路径，非本期主目标）。

---

## 5. 功能需求（FR）

> 编号规则：FR-x。每条含「作为[角色]，我希望[能力]，以便[收益]」。**依赖顺序**在末尾统一说明。

### 5.1 六专家（Specialist Agent Layer）

**FR-1 Data Select（数据选择专家）**
作为风控建模师，我希望系统有一个 Data Select 专家，根据漂移信号产出「客群选择 + 配置」动作，以便调整训练分布（训练集本身），从上游数据语义层面恢复性能。
- 输入：漂移信号（KS 衰减、PSI 热力、场景类型）。
- 输出：**可审计的 cohort DSL**（结构化 JSON：`obs_window` 观察窗口、`perf_window` 表现窗口、`cohort_filter` 客群过滤规则），**绝不产出裸 SQL**；由 pandas 解释执行。
- LLM：✓（用 LLM）。
- 约束：不得使用任何泄露列定义客群/过滤（见 FR-7 泄露禁用规则）。

**FR-2 Feature Select（特征选择专家）**
作为风控建模师，我希望系统有一个 Feature Select 专家，根据业务需求从 feature catalog 中提名「候选特征」，以便在丰富特征池上做「选」。
- 输入：业务需求（场景上下文、目标）。
- 输出：候选特征清单（从 200–400 列 catalog 中提名）。
- LLM：✓（用 LLM）。
- **硬边界**：只能「选/筛」，不能「造」特征（论文明确的能力天花板）；重申不得提名任何泄露列。

**FR-3 Feature Filter（特征过滤专家，确定性）**
作为风控建模师，我希望系统有一个 Feature Filter 专家，基于 IV/PSI 统计对候选特征做确定性过滤，以便剔除不稳定/弱区分特征且不被 LLM 随机性污染。
- 输入：每特征的 IV、PSI 统计值。
- 输出：过滤后的特征清单（含被剔除项及剔除原因）。
- LLM：✗（**确定性逻辑**）。
- 过滤规则须可配置但默认对齐论文：特征 PSI > 0.10 剔除、IV 低于弱阈值（如 IV < 0.02）剔除。

**FR-4 Train Strategist（训练策略专家）**
作为风控建模师，我希望系统有一个 Train Strategist 专家，根据评估反馈产出**语义级训练指令**（意图），以便底层 solver 映射到具体超参，避免 LLM 直接吐数值。
- 输入：上一轮评估反馈（gap、过拟合迹象等）。
- 输出：语义意图 + 配置（如 `strategy="high_regularization"`、`intent="prioritize generalization, accept minor KS trade-off"`）。
- LLM：✓（用 LLM）。
- **动作粒度铁律**：LLM 只发意图，不吐具体超参数值；具体 LightGBM 超参由确定性 solver 映射。

**FR-5 Model Eval（模型评估专家，确定性）**
作为风控建模师，我希望系统有一个 Model Eval 专家，把原始数值日志 + SHAP 聚合成结构化报告，以便为下游 Explanation 与终止判断提供稳定、可复现的依据。
- 输入：原始指标（KS/PSI/Gap/AUC/IV）+ SHAP 输出 + 训练日志。
- 输出：结构化报告（数值指标 + 诊断标志 + 样本量变化）。
- LLM：✗（**确定性逻辑**）。

**FR-6 Explanation（解释专家）**
作为风控建模师，我希望系统有一个 Explanation 专家，把 Model Eval 的结构化报告提炼成**自然语言状态 s_t**，以便 Orchestrator 下一轮读取 s_t 闭合感知回路。
- 输入：结构化报告 + SHAP 要点。
- 输出：自然语言状态 s_t（**只输出 s_t，不输出完整三元组**）。
- LLM：✓（用 LLM）。

**FR-6b 通信铁律（跨专家约束）**
作为合规角色，我希望六专家**只与 Orchestrator 通信、彼此绝不直连**，以便保留可审计的层级通信轨迹。

### 5.2 Rule Stream（规则流，确定性硬约束）

**FR-7 Rule Stream 硬约束引擎**
作为合规角色，我希望系统有确定性规则引擎编码不可谈判约束，以便在行动下发前砍掉约 30% 非法候选动作、杜绝 reward hacking。每条硬约束须同时满足三个形态：① deterministic 代码校验（硬拦截主形态）、② system prompt 软引导、③ 事后代码级 deterministic validation（硬兜底）。必须覆盖以下硬约束：

1. **FR-7a 特征 PSI < 0.10（部署门槛）**：任一入选特征的 PSI ≥ 0.10 即违规（默认场景阈值，可配置 per-scenario profile）。
2. **FR-7b 观察窗口上限**：观察窗口超过给定上限（默认按论文：高漂移分段推荐最大 90d；全局上限可配置）即违规。
3. **FR-7c 泄露列禁用**：任何客群过滤、特征提名、训练特征不得使用 `01_数据探查笔记` §泄露高风险列清单中的字段（还款表现类、事后查询类、困难/结算类等 look-ahead 列）。
4. **FR-7d 最小样本量**：每个风险分段（好/坏样本）在训练、验证、OOT 各集的最小样本量阈值，低于即违规。

**FR-8 Rule Stream 校验产出**
作为开发者，我希望 Rule Stream 校验返回结构化结果（`pass` / `violations[]`），并给出**可读报错**（如 `Rejected: 特征 'xxx' 的 PSI=0.14 > 0.10，请修改。`），以便 generate-then-validate 的 re-prompt 可携带明确错误信息。

### 5.3 Retrieval Stream（检索流）

**FR-9 Retrieval Stream：s₀ 编码 → top-3 → few-shot**
作为风控建模师，我希望系统在遇到漂移事件时，用嵌入模型编码当前漂移状态 s₀（漂移幅度、受影响特征类别、场景类型），从 Trajectory Memory 检索**余弦相似 top-3** 历史轨迹，并把它们格式化为**结构化 few-shot** 喂给 Orchestrator，以便冷启动免盲搜、迭代轮数下降（论文相对 rule-only 降 43%）。
- 嵌入：走 API 网关 `Qwen3-Embedding-8B`。
- 向量索引：本地 numpy 余弦相似（无需 chromadb，但须可审计、可持久化）。
- 检索结果是**完整推理轨迹**（state-action-outcome 序列），非静态文档。
- 相似度低于阈值（如 < 0.6）时须在返回中显式标记「弱匹配」，供 Orchestrator/转人工判断（对应论文 Case 1 失败模式）。
- 冷启动（记忆为空）须优雅降级：返回「无历史轨迹」，仅靠规则 + 偏好引导继续。

### 5.4 Alignment Stream（对齐流，no-DPO 替代）

**FR-10 复合偏好评分器（no-DPO 确定性替代）**
作为开发者，我希望系统用**确定性偏好评分器**替代 DPO，定义 `R(τ) = α·Rperf − β·Cstab − γ·Cgap`，权重 **α=1.0, β=2.0, γ=1.5**（稳定性 > 泛化 > 原始性能），以便把专家判断内化为可计算、可单测的排序标准。其中：
- `Rperf` = OOT 上 KS 恢复（`KS_final − KS_trigger`，越高越好）；
- `Cstab` = 最终模型打分分布相对生产总体的 PSI（越低越好）；
- `Cgap` = |训练 KS − OOT KS|（越低越好）。

**FR-11 best-of-N 选择 + 偏好引导**
作为风控建模师，我希望系统在 generate-then-validate 的 **generate 步对候选计划做 best-of-N 评分/排序选择**（N 次生成计划或计划选项，按 FR-10 评分器选优），并将「稳定性 > 泛化 > 原始性能」的偏好写进 system prompt，以便在 no-DPO 的情况下向稳定性强的方案倾斜。**文档中全程标注这是 no-DPO 替代（非等价实现）**。

### 5.5 Stream Fusion（generate-then-validate）

**FR-12 Stream Fusion**
作为开发者，我希望 Orchestrator 按「generate-then-validate」协议融合三流：接收「硬约束（system 指令）+ top-3 检索轨迹（few-shot）+ 当前状态 s_{t-1}（输入）」→ 生成候选行动计划 → Rule Stream 确定性校验 → 违规带明确报错 re-prompt → 校验通过后才下发 Specialist 层。要求：
- re-prompt 携带明确违规原因（FR-8）。
- 1–2 次重提示内收敛（超过上限视为本轮生成失败，记入审计并走转人工/终止判定）。

### 5.6 Algorithm 1 主循环

**FR-13 Algorithm 1 主循环（骨架固定、决策自适应）**
作为风控建模师，我希望系统按论文 Algorithm 1 骨架循环，每步「执行一步 → 拿真实 o_t → 更新 s_t → 塞回 LLM → 决定下一步」（闭环，**非**一次性规划全轨迹）。四阶段：
1. **Phase 1 Knowledge Synthesis**：`Plan_t ← ORCH(s_{t-1}, Alignment, Retrieval, Guardrails)` 综合三流产单步计划。
2. **Phase 2 Action Execution**：若 `Plan_t` 为 TERMINATE 则 break；否则解析动作 `a_t` 并派发（Delegate）给对应 Specialist，拿到 `o_t`。
3. **Phase 3 Memory & Update**：`SaveToMemory(s_{t-1}, a_t, o_t)`；`s_t ← UpdateState(s_{t-1}, o_t)`。
4. **Phase 4 Termination Check**：若 `CheckGuardrails(s_t) and TargetMet(s_t)` 则返回 `Model_t`（Success）。

**FR-14 双终止路径 + 转人工**
作为风控建模师，我希望主循环支持两个终止路径，以便同时尊重 LLM 主观判断与系统客观达标：
1. **LLM 主动 TERMINATE**：跳出循环（但仍需 Phase 4 客观校验，非无条件成功）。
2. **系统客观双达标**：护栏 ✅ 且 目标 ✅ 才 `return Success`（缺一不可）。
- 跑满 `Tmax` 仍不达标 → 返回轨迹中**最优模型**（按复合评分 / 护栏达标优先）或 **转人工（Human Handover）**，并产出诊断报告（含未达标原因、n 轮尝试摘要）。

### 5.7 结构化记忆与审计

**FR-15 结构化记忆落盘**
作为开发者，我希望每轮严格类型三元组 `⟨s_t, a_t, o_t⟩` 落盘（`logs/`），形成持久化 Trajectory Memory，以便语义检索复用 + 审计回溯。
- s_t：模型健康快照（KS 衰减、PSI 分箱热力、不稳定特征、观察窗口、样本量）。
- a_t：动作的语义意图 + 配置（如 `DataSelect(obs_window=90, cohort_filter="...")`）。
- o_t：结构化执行结果（更新后指标、诊断标志、样本量变化）。

**FR-16 审计轨迹完整落盘**
作为合规角色，我希望**每轮 LLM 完整 prompt/response**（含 system 指令、few-shot 内容、当前状态输入、模型输出）落盘，与三元组一一对应，以便审计员可逐步 challenge 每个决策。落盘内容不得包含 LLM/Kaggle 密钥。

### 5.8 数据与特征扩张

**FR-17 数据加载与目标映射**
作为开发者，我希望系统加载 `data/raw/accepted_2007_to_2018Q4.csv.gz`（约 2.26M 行、151 列），并按 `loan_status` 映射二分类违约标签：坏(=1) 为 `Charged Off`/`Default`/`Late (31-120 days)` 及 policy 变体；好(=0) 为 `Fully Paid`；`Current`/`In Grace Period`/`Late (16-30 days)`/`Issued` 等未成熟/中间态按明确的 issue 时点快照策略纳入或剔除（**精确定义以 TRD 为准**）。

**FR-18 泄露列清单维护**
作为开发者，我希望系统维护一份**集中、可复用的泄露列/无用列清单**（对应 `01_数据探查笔记` §泄露高风险），供 FeatureFilter / Rule Stream / cohort DSL 共同引用，避免多处分散导致漏拦。清单须区分「泄露列（禁用）」与「借款时点历史信用状态（可用特征）」（如 `acc_now_delinq`、`pub_rec*` 等）。

**FR-19 特征扩张 Phase 0（先于 agent）**
作为开发者，我希望在 agent 运行**之前**，把 151 原始列 + 构造特征扩充到 **200–400 列** feature catalog，交给 FeatureSelect/FeatureFilter 选筛。扩张方向（均须避免泄露）：比率类（`loan_amnt/annual_inc`、`installment/annual_inc` 等）、FICO 组合（均值/差）、时间类（`issue_d`→年月季、`earliest_cr_line`→信用史长度）、编码类（`grade`/`sub_grade`/`emp_length` 序数化、类别编码慎用 target-encoding 且用训练期内/OOF 计算）、聚合/缺失类（缺失计数、`num_*` 组合、`revol_util` 分箱）。

**FR-20 漂移/刷新事件构造（时序切分范式）**
作为风控建模师，我希望系统按 `issue_d` 构造「train 基线窗口 → 后续 OOT 窗口」的时序切分；当基线模型在 OOT 上 KS 相对训练衰减 **> 0.03** 即触发一次「刷新事件」。要求：
- 用多个 OOT 窗口构造多场景，映射论文 Behavioral / Mild-Stable / Structural 多类漂移（具体切分与场景定 TRD）。
- 严禁未来信息泄露：训练特征仅可用借款时点及之前信息；目标标签仅可用观察期已出清样本。

### 5.9 指标计算（确定性、可单测）

**FR-21 指标计算**
作为开发者，我希望 KS/PSI/Gap/AUC/IV 全部按 `00` 文档 §3 定义实现为**纯函数**，以便可单测（构造已知分布断言）。定义固定如下：
- **KS**：`max_bins |CDF_good(bin) − CDF_bad(bin)|`，在模型打分分布十分位/分档上计算。
- **PSI**：`Σ_bins (actual% − expected%) · ln(actual%/expected%)`，expected=基线总体打分分布，actual=当前打分分布；支持总体 PSI 与逐特征 PSI。
- **Gap**：`|训练 KS − OOT KS|`。
- **AUC**：ROC 面积。
- **IV**：`Σ_bins (good% − bad%) · ln(good%/bad%)`。

### 5.10 消融实验与报告

**FR-22 消融实验（四档）**
作为风控建模师，我希望系统跑通四档渐进消融，各自可独立配置并产出指标，以便隔离三者贡献：
1. **HPO-Only**：固定（stale）数据集上的 LightGBM 超参优化（对应 AutoML，无迭代决策）。
2. **Rules Only**：Rule Stream + Orchestrator，无 Retrieval、无 Alignment 偏好。
3. **Rules+Retrieval**：再加 Retrieval Stream。
4. **Full**：三流齐全（含 no-DPO Alignment 替代）。

**FR-23 消融报告**
作为风控建模师，我希望消融输出对齐论文 Table 3 的报告（Rounds、∆KS、∆PSI、∆Gap，相对基线），如实记录每档结果，不伪造、不粉饰；若某场景未达论文幅度，如实报告差异与可能原因。

---

### 5.11 FR 依赖顺序（实现必须遵循）

```
指标(FR-21) ─────────────────────────────────────┐
   ↓ 先于                                        ↓
泄露清单(FR-18) → 数据加载/目标(FR-17) → 特征扩张(FR-19)
   ↓                                            ↓
漂移/事件构造(FR-20)                            ↓
   ↓                                            ↓
Rule Stream(FR-7/8) ← 需要指标 + 泄露清单        ↓
   ↓（Rule Stream 是 Fusion 前置）               ↓
Structured Memory(FR-15/16)                     ↓
   ↓                                            ↓
Retrieval(FR-9) 需要 Embedding+Memory            ↓
Alignment 评分器(FR-10/11) 需要指标 ✓           ↓
   ↓                                            ↓
Stream Fusion(FR-12) → Algorithm1 主循环(FR-13/14) 需要以上全部
   ↓
六专家(FR-1~6) 在 Fusion 派发时被调用（FeatureFilter/ModelEval 依赖指标）
   ↓
消融(FR-22/23) 最后，复用主循环+各流开关
```
**关键依赖**：必须先有 `metrics`（FR-21）才有 FeatureFilter（FR-3，IV/PSI 阈值）、偏好评分器（FR-10）、终止判定（FR-14）与漂移触发（FR-20）。必须先有 Memory（FR-15）才有 Retrieval（FR-9）。Rule Stream（FR-7/8）是 Fusion 的前置校验，必须先于主循环完成。

---

## 6. 非功能需求（NFR）

**NFR-1 可复现性**：固定 `SEED=42`；所有随机源（采样、LightGBM、LLM temperature=0）可复现；一次命令即可从原始数据重跑到最终报告。

**NFR-2 成本控制（LLM 只在决策点调用）**：每轮 LLM 调用仅限 1 次 Orchestrator 决策 + 极小量 Specialist 解释（Explan/Select 类）；**绝不逐行/逐样本调 LLM**；嵌入仅在与轨迹记忆交互时调用，且可缓存。

**NFR-3 确定性组件纯函数化**：FeatureFilter、ModelEval、RuleStream、metrics、solver（意图→超参映射）、cohort DSL 解释器、偏好评分器，均设计为**纯函数**（同输入同输出、无副作用），便于单测与审计。

**NFR-4 审计完整性**：全轨迹每轮 s/a/o + 每轮 LLM prompt/response 完整落盘，非易失、可回溯，且敏感密钥永不落盘/打印。

**NFR-5 性能（CPU / 无 GPU）**：LightGBM 4.7.0 CPU 可训练，4 核 / 7GB 内存环境内，单次刷新训练在可接受时长（分钟级）完成；评估子集规模按 `EVAL_SUBSET_SIZE=2000` 量级控制以控 token 成本。

**NFR-6 可单测**：所有确定性逻辑（metrics 数值正确性、rule stream 判定、solver 映射、cohort DSL 解释、偏好评分）有断言可覆盖；测试不依赖 LLM API。

**NFR-7 敏感信息隔离**：LLM 密钥、Kaggle 密钥只从 `/root/.env` 读取，不出现在任何被提交或打印的日志、报告、轨迹文件中。

---

## 7. 验收标准（Acceptance Criteria）

> 对照 `00` 文档 §7 三条 + 无卡第四条，细化为可量化判定阈值。

**AC-1 端到端刷新收敛**
- **AC-1.1**：在 Lending Club 时序切分上构造至少一个「KS 衰减 > 0.03」的刷新事件，ACRM 主循环自主运行。
- **AC-1.2**：一轮刷新达成以下**任一**结果即视为合规收敛：① 客观双达标（`CheckGuardrails` 通过 且 `TargetMet` 通过：OOT KS 相对触发点恢复、最终 PSI < 0.10、Gap 不超阈值）；或 ② LLM 主动 TERMINATE 且 Phase 4 客观校验通过；或 ③ 跑满 Tmax 后返回轨迹最优模型或转人工，且给出可读诊断报告。
- **AC-1.3**：该次刷新全轨迹（每轮 s/a/o）+ 每轮 LLM prompt/response 完整落盘于 `logs/`，可回溯。
- **AC-1.4**：全程无泄露列被用于训练特征（可用 FR-18 清单做自动断言）。

**AC-2 消融结论方向对齐论文 Table 3**
四档消融须同时满足以下方向性判定（相对 Manual 基线）：
- **AC-2.1**：HPO-Only 稳定性最差 —— 其 PSI **> 0.10 或 高于其余三档**（方向对应论文 ∆PSI=+.037）。
- **AC-2.2**：Rules Only 恢复合规（PSI < 0.10 或显著低于 HPO-Only）但**迭代轮数多于 Rules+Retrieval**（方向对应论文 15.8 vs 5.2 天 / 14.2 vs 8.1 轮）。
- **AC-2.3**：Rules+Retrieval 轮数显著低于 Rules Only（论文降 ~43%；此处接纳「明显下降」即可，具体比例因数据而异，如实报告）。
- **AC-2.4**：Full 在**不损失 KS 的前提下**稳定且 Gap 最低/较低（方向对应论文 ∆KS=+.005、∆PSI=−.026、∆Gap=−.009），即「稳定且不失 KS」。
- **AC-2.5**：所有结论基于同一套指标定义（FR-21），并如实记录；不达标处如实报告差异与原因，不编造。

**AC-3 确定性组件单测**
- **AC-3.1**：`pytest` 覆盖 metrics（KS/PSI/Gap/AUC/IV 在已知分布上的数值正确性）、rule stream（PSI<0.10 / 窗口上限 / 泄露列 / 最小样本量四类判定）、solver 语义→超参映射、cohort DSL 解释、偏好评分器 R(τ) 权重正确性。
- **AC-3.2**：上述测试**不依赖 LLM API、不依赖 GPU**，可离线跑绿。

**AC-4 无卡可复跑**
- **AC-4.1**：仅 CPU（4 核 / 7GB）+ 已装 Python 依赖 + LLM/嵌入/Kaggle API 三者可用即可复跑全部流程。
- **AC-4.2**：不出现任何 GPU/训练（DPO/SFT）依赖调用。

---

## 8. 依赖与假设

| 依赖/假设 | 说明 | 若失效的应对 |
|---|---|---|
| 数据可用 | Lending Club `accepted_2007_to_2018Q4.csv.gz` 下载中（~374MB） | 下载失败 → 回退 Home Credit（备选） |
| LLM API 可用 | 网关 `https://api.scnet.cn/api/llm/v1`；主模型 `GLM-5.3-Flash`（orchestrator）、嵌入 `Qwen3-Embedding-8B` | 额度耗尽 → 切备选 DeepSeek（`settings.py` 已配） |
| 无 GPU | 不作 DPO/SFT | DPO 用 FR-10/11 确定性替代 |
| LLM 输出带 reasoning_content | GLM-5.3-Flash 先吐 reasoning，须给足 token（默认 4096） | 解析时剥离 reasoning，只取最终计划 |
| 漂移可实测 | Lending Club 天然漂移（2007–2018 金融危机/政策切换） | 需 Phase 1 实测确认衰减幅度 |
| 特征扩张可落地 | 151→200–400 列，纯 Python/规则构造 | 若列数不足，如实报告实际 catalog 规模 |
| Current/中间态处理 | 有明确 issue 时点快照策略 | 以 TRD 精确定义并写死，保证可复现 |

---

## 9. 风险与开放问题

**风险**
1. **LLM 速率/额度**：决策点每轮 1 次 + 消融多档多场景，token 消耗不小；GLM 额度可能耗尽，需切备选 DeepSeek 并控制 `EVAL_SUBSET_SIZE`。
2. **下载慢/中断**：374MB 压缩包，网络不稳可导致 Phase 1 卡住，需校验文件完整性。
3. **Lending Club 漂移幅度未知需实测**：论文 δ=0.03 触发阈值未必在该公开数据上自然出现；若各 OOT 窗口 KS 衰减不足 0.03，需标定/放宽或构造更强切分，否则「刷新事件」无法触发。
4. **concept drift 幅度/PSI 阈值需按场景标定**：论文自身在 Case 2 出现「PSI 0.10 全局阈值与 KS 冲突」死锁，被迫按场景放宽到 0.12；本复现默认 0.10，但需预留 per-scenario 可配置。
5. **no-DPO 替代不等价**：确定性评分器 + best-of-N 可能达不到 DPO 对齐的 trade-off 内化效果（尤其 Gap 指标）；Full 档可能追不平论文幅度，须如实报告。

**需评审确认的开放决策点（重点）**
1. **Lending Club 漂移触发阈值标定**：0.03 的 KS 衰减阈值是否在该数据上可直接沿用？若不足，是接受「构造性切分触发」还是放宽阈值？这直接决定「刷新事件构造」与 AC-1 的成立。
2. **Current / 中间态贷款处理**：`Current`、`In Grace Period`、`Late(16-30)`、`Issued` 是剔除还是按 issue 时点快照归善？这影响目标分布与好坏样本量（牵连 FR-7d 最小样本量），需在 TRD 前拍板。
3. **消融基线的具体化**：Manual Expert 基线在本复现中没有「真人专家」可对标，AC-2 的 ∆ 值以什么为参照（e.g. 以 HPO-Only 或固定 stale 基线为准）？以及四档各自「固定/可变」的切分口径要统一，否则方向性结论不可比。