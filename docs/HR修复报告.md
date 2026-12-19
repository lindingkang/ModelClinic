# HR 修复报告（Tester 阶段）

> 分支：`repair/hr`（基于 `main` 初始快照 `ad27875`）。
> 范围：owner 拍板 —— **HR-1 不做**；**HR-2 整体重构**；**HR-8 按建议**；HR-3/4/5/6/7 一并修复。
> 结论：**HR-2/3/4/5/6/7/8 已完成并回归通过；HR-1 未做（需网关 tool calling 实测）。**

## 一、回归总览
- `pytest`：**74 passed**（原 61 + 新增 13，见 `tests/test_hr_fixes.py`）。
- `compileall`：src / experiments / config 全部通过。
- 真实数据离线全链路冒烟（假 LLM，不耗 token）：DataSelect→FeatureSelect→FeatureFilter→
  TrainStrategist→Explanation→Terminate 跑通，SHAP 正常产出，策略由专家自决，`train_attempts` 正确累积。

## 二、逐条对照

### HR-2（整体重构）Orchestrator 只路由+装配输入+裁决
- Orchestrator 输出改为 `{"action","intent","reasoning"}`，**不再给产物**（`llm/prompts.py::_routing_schema`）。
- `Plan` 新增 `intent`（`types.py`）；`parse_action` 用 `plan.intent` 作为 `Action.intent`。
- 各专家在 `config` 无产物时**自行决定** artifact（DataSelect/FeatureSelect/TrainStrategist 调自身 LLM；
  FeatureFilter/ModelEval 确定性）。保留「config 显式 hint」路径供回放/单测。
- 验收：`test_hr2_plan_carries_intent_not_artifact`、`test_hr2_specialist_decides_artifact_from_typed_input`、
  `test_hr2_full_run_specialist_strategy_not_from_orchestrator`（全链路断言 orchestrator 未下发 strategy，
  且 `train_attempts` 由专家产生 high_regularization）。

### HR-3 各专家 typed input 对齐 Table 1
- DataSelect：漂移诊断（ks_base→ks_trigger、Δ、相对衰减、漂移特征、目标 KS）+ **业务硬约束（受保护客群）**。
- FeatureSelect：**业务要求 biz req + 特征目录业务语义**（`_FEATURE_SEMANTICS`/`describe_feature`；不喂 IV/PSI）。
- TrainStrategist：当前指标 + **历次尝试 prior_attempts** + **样本量 + 特征数**（`train_attempts` 累积）。
- Explanation：report + **SHAP**（`lgbm.shap_contributions` 用 LightGBM `pred_contrib`，无额外依赖）。
- Orchestrator 在 `_prepare_typed_inputs/_refresh_typed_inputs` 装配并注入 `context`。
- 验收：`test_hr3_typed_prompts`、`test_hr3_shap_contributions`。

### HR-4 / HR-7 记忆与每轮决策依据
- `_history_text` → **完整 ⟨s,a,o⟩**（含每步执行后指标 `_post_metrics`），不再压一行。
- 检索暖机：`run()` 前 `MemoryManager.warmup()` 从 `logs/**/trajectory_*.json` 灌入索引；结束后
  `remember()+save()` 持久化 `memory_index.npz`。新增 `RetrievalStream.warmup_from_logs` 与 `MemoryManager`
  （长期 SAO 唯一写/存/召回入口；审计仍由 `Recorder(audit)` 负责）。
- 修复回读 bug：`memory/trajectory.py::_coerce_agent` 把 agent 字符串还原为 `AgentType`（否则暖机序列化崩溃）。
- Tmax：`run_refresh`/`run_ablation` 默认 **8**（≥6）。preliminary 评估改 `fast=True`（`PRELIM_ESTIMATORS`）。
- 验收：`test_hr4_history_text_full_sao`、`test_hr4_retrieval_warmup`、`test_hr7_default_tmax_at_least_6`。

### HR-5 best-of-N 真正生效
- 候选生成温度：`use_best_of_n` 时 `LLM_CANDIDATE_TEMPERATURE=0.8`，否则 0.0（`_generate_plan`）。
- `run_refresh`/`run_ablation` 默认 `best_of_n=None → settings.BEST_OF_N(3)`。
- 边界：`_score_candidate` 对 Terminate 不打分；评分用**浅拷贝**（避免 deepcopy 大 DataFrame）。
- 验收：`test_hr5_candidate_temperature`。

### HR-6 多视图编码 + 晚期融合
- `memory/index.py`：`MultiViewEmbedder` 产出 `global`（~14 维 robust 归一）/ `feature`（特征名 md5 hashing 到
  `RETRIEVAL_HASH_DIM`，权重=PSI+IV）/ `segment`（客群短向量）；**不使用 scenario_id（去标签泄漏）**。
- `MemoryIndex` 存 per-view 向量；检索 `sim = w_g·cos_g + w_f·cos_f + w_s·cos_s`（`RETRIEVAL_VIEW_WEIGHTS`，晚期融合）。
- 验收：`test_hr6_multiview_no_scenario_leak_and_late_fusion`（同指标不同 scenario_id 向量一致）。

### HR-8 收敛严格对齐论文
- `target_met = ks_oot ≥ 场景目标 KS`；**删除 `not_degraded(gap≤初始gap)`**。
- `_target_ks`：`ScenarioConfig.target_ks` > **事件/生产口径原始触发点 `ks_base`** > 重校准兜底；
  `load_context` 保存 `_baseline_trigger`，避免被重校准污染。
- `check_guardrails` 增补**模型级 PSI < psi_threshold**（新 `RuleType.MODEL_PSI`）。
- `run_refresh` 打印 `Rperf = KSfinal − 事件 KStrigger` 与 `target_met`。
- 验收：`test_hr8_target_met_uses_target_ks_not_gap`、`test_hr8_target_ks_defaults_to_event_baseline`、
  `test_hr8_guardrails_include_model_psi`。

### HR-1（未做）
- 按 owner 决定跳过（tool calling 需网关实测，风险高）。`extract_json` 兜底保持现状。

## 三、影响文件
`src/acrm/types.py` · `config/settings.py` · `src/acrm/llm/prompts.py` · `src/acrm/llm/client.py`(温度透传) ·
`src/acrm/agents/{data_select,feature_select,train_strategist,explanation}.py` · `src/acrm/models/lgbm.py` ·
`src/acrm/memory/{index,trajectory}.py` · `src/acrm/knowledge/retrieval.py` · `src/acrm/knowledge/rules.py` ·
`src/acrm/orchestrator.py` · `experiments/{run_refresh,run_ablation,_common}.py` · `tests/test_hr_fixes.py`。

## 四、已知限制 / 后续
1. **未跑真实 LLM 端到端**（受 API 额度限制）：逻辑由单测 + 假 LLM 全链路覆盖；真正实验需 `LLM_API_KEY`。
2. **best-of-N 默认 3** 会显著增加 LLM 调用（每步多次专家调用）；成本敏感时用 `--best-of-n 1`。
3. **target_ks 默认=事件 ks_base**：这是「恢复到漂移前水平」的原则性默认；如需论文 0.385 等式目标，
   在 `ScenarioConfig.target_ks` 或 `SCENARIO_PROFILES` 显式配置。
4. **检索暖机跨场景**：冷启动首跑仍可能为空；建议先跑若干事件暖机。弱匹配有 `[WEAK_MATCH]` 标注。
5. **候选评分浅拷贝前提**：专家以「替换」方式更新 `train_df/feature_cols/report`，不做就地修改；
   `train_attempts` 已单独复制。若未来新增就地修改型专家，需回到深拷贝。

## 五、复跑命令
```bash
python3 -m pytest tests/ -q
python3 -m experiments.run_refresh --scenario mild_stable_0 --subset 50000 --tmax 8 --best-of-n 1
python3 -m experiments.run_ablation --scenario mild_stable_0 --subset 50000 --tmax 8 --best-of-n 1
```

## 六、真实长跑结果与进一步修复（2026-12-19）

真实 LLM（GLM-5.3-Flash）端到端已跑通（token 充足），`mild_stable_0` / subset 50000。

### 6.1 新发现并修复：preliminary 与正式训练口径不一致
- 现象：`_refit_and_eval` 用 `fast=True`（80 树），TrainStrategist 用正式（500 树）；
  同策略下 gap 分别为 0.026 vs 0.140，编排器误判"欠拟合"→ `more_capacity`，OOT 0.309→0.291 自激震荡。
- 修复：preliminary 改用**同一正式训练口径**（去掉 fast）。修复后各步指标可比，震荡消失。

### 6.2 收敛结果
| 实验 | 目标 | 结果 | 轮数 | KS_oot | PSI | Gap |
|---|---|---|---|---|---|---|
| realistic（旧口径） | 0.315 | HUMAN_HANDOVER | 9 | 0.308 | 0.022 | 0.026 |
| strict（旧口径） | 0.391 | HUMAN_HANDOVER | 10 | 0.315 | 0.015 | 0.032 |
| **t310（修复后）** | **0.31** | **CONVERGED** | **1** | **0.311** | **0.009** | 0.175 |
| t315（修复后） | 0.315 | HUMAN_HANDOVER | 24 | 0.309 | 0.014 | 0.140 |

- **结论**：达到数据可达目标（0.31）可**严格收敛**（guardrails ∧ KS_oot≥target），第 1 轮即达成。
- 0.315 略高于 LC 天花板（≈0.312–0.314）→ 无法稳定越过；0.391 在 LC 上不可达（HR-8 已声明）。

### 6.3 消融（tmax=3，忠实复跑）
- hpo_only 0.312/0.009/0.272；三档 agent 终值均 0.309/0.014/0.140。
- 三档**动作路径不同**（rules_only: TrainStrategist→FeatureSelect→FeatureFilter；
  rules_retrieval: FeatureFilter→TrainStrategist×2；full: FeatureFilter→TrainStrategist→ModelEval），
  但最终收敛到同一 `high_regularization` 模型 → 终值相同。属数据/模型容量限制，非消融失效。
- 报告已新增"轨迹差异"表；消融支持 `--target-ks` 指定可达目标。

### 6.4 防中断 / 断点续跑
- `experiments/run_suite.py`：哨兵断点、指数退避重试、文件锁、原子写。
- `experiments/supervise.sh`：进程级看门狗，崩溃/中断后从断点重启；配合 `setsid` 脱离终端。
- 详见 `docs/中断诊断与复跑机制.md`。
