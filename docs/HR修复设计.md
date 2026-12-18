# HR 修复设计（PM/TRD 阶段）

> 依据 `docs/人工复审记录.md`（HR-1~HR-8）。owner 拍板：**HR-1 不做；HR-2 整体重构；HR-8 按建议**。
> 分支 `repair/hr`；`main` 保留初始快照 `ad27875` 兜底。

## 目标与边界
- 目标：让实现与论文 Algorithm 1 / Table 1 / §E.6 对齐；消除 HR 记录的根因，而非打补丁。
- 不做：HR-1（tool calling，需网关实测）。
- 验收：61 项既有单测保持绿 + 新增回归按 HR 逐条覆盖；离线可测（不依赖 LLM/GPU）。

## 逐条改法

### HR-2（整体重构）职责边界：Orchestrator 只路由+装配输入+裁决
- **Prompt**：Orchestrator 输出改为 `{"action": <enum>, "intent": "<高层语义意图>", "reasoning": "..."}`，
  **不再输出**特征清单/cohort DSL/具体 strategy。
- **Plan**：新增 `intent` 字段；`config` 仅作可选“路由提示”，生产流程不再承载产物。
- **专家决定产物**：各专家收到**自身 typed input**（见 HR-3）后自行产出：
  DataSelect→cohort DSL；FeatureSelect→候选特征；FeatureFilter→过滤（确定性）；
  TrainStrategist→语义策略；ModelEval→报告（确定性）；Explanation→NL 状态。
  （保留“若 config 显式给了产物则以 hint 形式采用”的兼容路径，供单测/回放，不影响生产契约。）
- **裁决**：Orchestrator 拿 ⟨s,a,o⟩ 后判下一跳与终止。

### HR-3 各专家 typed input 对齐 Table 1
| 专家 | 新增/修正输入 |
|---|---|
| DataSelect | 漂移诊断：ks_base→ks_trigger、Δ、相对衰减、psi、漂移特征/客群、**业务硬约束（受保护客群不得剔除）** |
| FeatureSelect | **业务要求（biz req）+ 特征目录业务语义**（不喂 IV/PSI，那是 FeatureFilter 的输入） |
| FeatureFilter | IV/PSI（已具备，确定性）✓ |
| TrainStrategist | 当前指标 + **历次 strategy 尝试及效果(prior_attempts)** + **训练/验证/OOT 样本量 + 特征数** |
| ModelEval | raw metrics（确定性）✓ |
| Explanation | report + **SHAP 特征贡献**（LightGBM `pred_contrib`，无需 shap 包） |

### HR-4 / HR-7 记忆与每轮决策依据
- `_history_text` → **完整 SAO 序列化**（含每步执行后的指标与诊断标志），不再压成一行。
- 检索冷启动：`run()` 前从 `logs/<sid>/trajectory_*.json` **暖机**灌入检索索引；运行后持久化
  `memory_index.npz`。新增 `MemoryManager` 作为长期 SAO 唯一写/存/召回入口（Recorder 仍只管审计）。
- Tmax 默认 **8**（≥6，留重复步余量），`run_refresh` / `run_ablation` 同步。
- `_refit_and_eval` 改为**便宜 preliminary**（fast 档：限制 n_estimators），权威指标由 TrainStrategist 全量训练给出。

### HR-5 best-of-N 真正生效
- 候选生成 temperature：best-of-N 开启时用 `LLM_CANDIDATE_TEMPERATURE=0.8`，否则 0.0。
- `run_refresh` 默认 `best_of_n=None`→取 `settings.BEST_OF_N(3)`（alignment 开启时）；`--best-of-n` 可覆盖。

### HR-6 多视图编码 + 晚期融合
- `MultiViewEmbedder`：全局短向量（~14 维，robust 归一+clip）/ 特征长向量（特征名 hashing 到固定维度，
  权重=PSI(+IV)）/ 客群视图（可选）。**不使用 scenario_id（去标签泄漏）**。
- `MemoryIndex` 存 per-view 向量；检索 `sim = w_g·cos_g + w_f·cos_f + w_s·cos_s`（晚期融合，权重可调）。

### HR-8 收敛严格对齐论文
- `target_met = ks_oot ≥ 场景目标 KS`；`收敛 = check_guardrails ∧ target_met`。
- **删除 `not_degraded(gap≤初始gap)`**；`ScenarioConfig.target_ks`（默认=漂移前基线 `trigger.ks_base`，可覆盖）。
- `check_guardrails` 增补**模型级 PSI < psi_threshold**（部署硬门槛）。

## 影响文件
`types.py` / `config/settings.py` / `llm/prompts.py` / `llm/client.py`(仅 temperature 透传) /
`agents/*.py` / `models/lgbm.py` / `memory/{index,trajectory}.py` / `knowledge/retrieval.py` /
`orchestrator.py` / `experiments/{run_refresh,run_ablation,_common}.py` / `tests/*`。

## 验收点（Tester）
1. 61 既有单测全绿。
2. 新增回归：HR-2（orchestrator 不再出产物/专家自决）、HR-3（typed input 注入）、HR-4（历史含指标+暖机）、
   HR-5（temperature/默认）、HR-6（多视图+晚期融合）、HR-7（SAO+tmax）、HR-8（收敛口径）。
3. 端到端/消融脚本可启动（真实 LLM 调用受额度影响，离线单测保证逻辑正确）。
