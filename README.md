# ModelClinic · 多智能体信贷风控模型自动刷新（ACRM 复现 + 可信闭环增强）

> **ModelClinic —— 会给风控模型看病的多智能体诊所。**
> 诊断漂移 → 开处方（adapt）→ 疗效达标才接受、不达标回滚停药 → patience 不过度治疗。

项目分两部分，篇幅一比一：
**Part A** 是对蚂蚁集团论文 **ACRM**（Automated Credit Risk Model Refreshing）的完整复现
（Lending Club 公开数据集，唯一跳过 DPO，全程标注 surrogate）；
**Part B** 是复现跑通后针对论文工程缺陷做的 **v8/v9 两轮系统性增强**——这部分是本项目
真正区别于"照论文跑一遍"的贡献。

---

## Part A · 复现基线：论文方法 → 可运行系统（约 1/2 篇幅）

论文核心思想：把「模型刷新」建模为带类型轨迹 `τ={(s,a,o)}`，Orchestrator 通过
**三流大脑（Rule 护栏 / Retrieval 检索 / Alignment 对齐）+ generate-then-validate**
路由专家、逐步闭环，最终 bounded automation（人工终审）。

| 论文章节 | 实现 |
|---|---|
| 3.0 轨迹形式化 | `src/acrm/types.py`（State/Action/Outcome/Step/Trajectory/Plan）|
| 3.1 Structured Memory | `memory/`（类型化三元组落盘 + 余弦向量索引）|
| 3.2 六专家 | `agents/`（原论文六专家完整实现，见下方收敛说明）|
| 3.3 Rule Stream | `knowledge/rules.py`（PSI/窗口/泄露列/最小样本 硬约束）|
| 3.3 Retrieval Stream | `knowledge/retrieval.py`（s₀ 多视图编码 → top-3 → few-shot）|
| 3.3 Alignment Stream | `knowledge/alignment.py`（**no-DPO surrogate**：R(τ)=αRperf−βCstab−γCgap + best-of-N）|
| 3.3 Stream Fusion | `knowledge/fusion.py`（generate-then-validate，违规 re-prompt）|
| Algorithm 1 | `orchestrator.py`（四阶段主循环 + 双终止 + 转人工）|
| 指标 | `metrics/`（KS/PSI/Gap/AUC/IV，确定性纯函数）|

**复现的诚实边界**：DPO 无 GPU → 复合偏好评分 + best-of-N 替代（全程标注 `no-DPO surrogate`）；
嵌入 API 余额不足 → 确定性结构化向量；Lending Club 稳态漂移温和，复现的是**架构与方向性**
而非论文 Table 3 数值。数据：`wordsforthewise/lending-club`（2007–2018 天然时序漂移）。

**复现产出**：3 个策展漂移事件（structural Δ=0.186 / behavioral Δ=0.088 / mild Δ=0.071）上，
2 个自主 CONVERGED、1 个转人工——复现论文「78% 自主 / 22% 人工」格局；四档消融
（HPO / Rules / Rules+Retrieval / Full）复刻论文 Table 3 的对照结构与方向性结论。

---

## Part B · 我的增强（v8+v9）：从"论文 demo"到"可信闭环系统"（约 1/2 篇幅）

复现跑通、真实长跑后，诊断出论文工程实现的**三个真实缺陷**（均有 80 轮轨迹实证），
v8/v9 逐层修复。**专家层也从论文的 6 个收敛为 3 个 + Terminate**。

### 诊断 1 · 闭环在测试集上"抽卡"，且错了不能悔 → 可信评测 + 接受/回滚（v8）

**问题**：论文流程把 OOT 同时当"动作选择依据"和"最终成绩"。真实 80 轮轨迹里最优出现在
第 1/2/9 轮、之后 70 轮 running-best 纹丝不动——这是在测试集上反复抽卡取最大值（噪声挖掘）；
且没有任何回滚机制，一个错误动作会永久污染后续所有轮次。

**增强**：
- **OOT 时间切分**：按 `issue_d` 切 validation（前 50%，**全部决策口径**）/ test（后 50%，
  仅 finalize 评估一次，物理隔离不回流选择）；
- **接受/回滚**：每轮动作 `Δks_val > 0.002` 且护栏通过才接受，否则整单回滚
  （训练集/特征集/策略/模型/报告原子恢复）；
- **patience 早停**：连续 K 轮无新 best → 停，不再为不可达目标空转。

**实证**：structural_0 场景在改造前 **80 轮 / 3065s 跑不完**（TMAX_EXCEEDED）；改造后
**8 轮 / 605s** 早停，全程 **6 次回滚**正确拦下劣化动作；最终 **test KS 0.3299 > val 0.3095**
——val/test 分离后无泄漏，模型在真正未见数据上泛化反而更好。

### 诊断 2 · 六专家一半空转，动作空间没有漂移适应 → 专家收敛 + Adapt 多模式（v8/v9）

**问题**：论文的 ModelEval / Explanation 不改变模型（mild 场景 80 轮中 ModelEval 占 23 轮
且 Δ≡0，纯耗预算）；FeatureFilter 放松后同样空转；而真正能治漂移的杠杆——
重加权、校准、近期训练——一个都不在动作空间里。

**增强**：专家层收敛为 **4 个 canonical 动作**：
`FeatureSelect`（前置确定性 PSI/IV 预筛 + LLM 增量增删）、`TrainStrategist`、
**`Adapt(mode)`**（单一专家、四模式，治三种漂移）、`Terminate`；旧六专家名保留为兼容别名
（`--legacy-actions` 可整体回退）。

| Adapt 模式 | 机制 | 治什么漂移 |
|---|---|---|
| `cohort` | 客群/观察窗口调整（吸收原 DataSelect） | 客群结构漂移 |
| `reweight` | 时间衰减 / 密度比 importance weighting | 协变量漂移 P(x) |
| `calibrate` | 先验修正 / isotonic / Platt / 阈值重设 | 标签/先验漂移 P(y) |
| `adapt_train` | 近期窗口训练 / 近期加权（v9 完整实现） | 概念漂移 P(y\|x) |

**实证**：空转与负贡献动作被信用系统确定性识别——同键连续 `|Δ|≤阈值` → `stalled`，
窗口内重复负贡献 → `banned`，命中后抑制重提示、耗尽则确定性兜底；真实运行中 LLM 路由
理由明确引用"XX 已连续无效被抑制"并主动换思路。

### 诊断 3 · 只有"封禁"没有"正反馈"，成绩无法对照 → 信用建议器 + 静态基线档（v9）

**问题**：v8 的抑制是纯负反馈，LLM 不知道"哪类动作近期有效"；也缺"不开 LLM、只用漂移
适应原语能到多少"的对照，agent 的相对价值无法校准。

**增强**：credit 动作建议器（按 `(action, mode)` 聚合接受率/平均 Δ，确定性推荐 1 条注入
prompt，非强制路由）；消融新增 `reweight_only` / `calibrate_only` 确定性静态档（validation
选优、test 一次性评估，与三档 agent 同表对照）；双口径指标（KS_val / KS_test / AUC /
校准后 KS / bad_rate，prevalence 风险显式提示）；审计即事实（每轮 `credit.jsonl` + `Recipe`
数据配方 + `final_test_eval.json`，报告可从审计重放）；全程可退（`V8_ENABLED` /
`V9_ENABLED` / `--legacy-actions` 单点开关，135 项测试全离线通过，默认行为零破坏）。

**护栏优先的实证**：真实运行中候选 FeatureSelect 拿到 `Δks_val=+0.0755` 的高收益，但因
模型级 PSI 超阈被**拒绝回滚**——宁可放弃高 Δ 候选也不接受破坏稳定性的方案（防 reward
hacking，稳定性 > 性能的偏好一以贯之）。

---

## 快速开始
```bash
# 1) 单测（135 项，全离线）
python3 -m pytest tests/ -q
# 2) 单次端到端刷新（真实 LLM 决策，约 2~4 分钟）
python3 -u -m experiments.run_refresh --scenario behavioral_0 --subset 50000 --tmax 4 --best-of-n 1
# 3) 消融（HPO / 静态基线 reweight·calibrate / Rules / Rules+Retrieval / Full）
python3 -u -m experiments.run_ablation --scenario mild_stable_0 --subset 50000 --tmax 3
# 4) 收敛实验一键报告（哨兵+轨迹+credit → markdown）
python3 -m experiments.report_converge --stdout
```

## 实验结果（诚实记录）

**v8/v9 闭环收敛**（可达目标 ks_trigger，真实 LLM，`docs/收敛实验报告.md`）：

| 事件 | 结果 | 轮数 | best_KS_val | KS_test | 回滚 |
|---|---|---|---|---|---|
| structural_0（最大漂移） | PATIENCE_STOPPED | 8（原 80 轮跑不完） | 0.3095 | 0.3299 | 6 |
| behavioral_0 | CONVERGED | 1 | 0.3203 | 0.2847 | 0 |
| mild_stable_0 | CONVERGED | 1 | 0.3394 | 0.2912 | 0 |

**复现格局**：3 个漂移场景（structural Δ=0.186 / behavioral Δ=0.088 / mild Δ=0.071），
2 个自主 CONVERGED、1 个早停/转人工——复现论文「78% 自主 / 22% 人工」的格局；
Lending Club 稳态漂移温和，复现的是架构与方向性而非论文 Table 3 精确数值
（详见 `docs/05_消融报告.md`）。**诚实边界**：ks_base 目标在当前数据切分下物理不可达，
任务已重定义为"validation 口径上超过静态基线且 test 无泄漏"。

## 文档导航
- `docs/00_上下文与技术决策.md` — 项目目标/架构/指标/技术栈；`docs/02_决策记录.md` — 9 条 ADR
- `docs/PRD.md` / `docs/TRD.md` + `docs/PRD_v8.md` / `docs/TRD_v8.md` / `docs/PRD_v9.md` / `docs/TRD_v9.md` — 需求与设计（v1→v9）
- `docs/优化规划.md` — 三层诊断与 v8/v9 进度总账
- `docs/收敛实验报告.md` — v8 闭环真实收敛实验（一键再生成）
- `docs/03_漂移分析.md` / `docs/05_消融报告.md` / `docs/开发说明.md` / `docs/测试报告.md` / `docs/缺陷清单.md`
