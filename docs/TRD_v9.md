# ACRM v9 · 技术设计文档（TRD_v9）

| 项 | 内容 |
|---|---|
| 文档名 | ACRM v9 技术设计文档 |
| 版本 | v9.0（Draft for Review） |
| 上游 | `docs/PRD_v9.md`、`docs/优化规划.md`（P1/P2/P3 剩余项） |
| 实现基线 | v8（提交 dd63faa）：3 专家 + Terminate、OOT val/test 切分、recipe 快照-接受-回滚、patience、credit 抑制、`Adapt(cohort/reweight/calibrate)` 确定性实现、`adapt_train` 桩、`--legacy-actions` / `V8_ENABLED=0` 回退 |
| 范围 | ① `Adapt(adapt_train)` 完整实现 ② 消融静态基线档 `reweight_only` / `calibrate_only` ③ credit 驱动的确定性动作建议器（无 BO） ④ converge 结果汇总工具 |
| 明确不做 | BO/bandit 库、独立 hypothesis agent、分段/ensemble、80 轮长跑、改 `/root/.env`、重写 v8 机制、git 提交 |
| 兼容目标 | 现有 112 测试全绿；旧轨迹/审计/credit.jsonl 可读；`V8_ENABLED=0` / `V9_ENABLED=0` 时不启用任何 v9 新行为 |

---

## 1. 设计原则

1. **继承 v8 不变量**：INV-1（test 物理隔离）~ INV-5（credit eval_set=val）全部继续有效；v9 不放宽任何"选择只看 validation"口径。
2. **v9 双门控**：所有 v9 行为生效条件 = `V8_ENABLED=1 且 V9_ENABLED=1`；`V8_ENABLED=0` 回到 v7/v8 语义，`V9_ENABLED=0` 单点关闭 v9。
3. **确定性优先**：adapt_train 切窗/加权、静态基线、动作建议器全部为纯函数/确定性流程，可单测可重放；LLM 只做语义选择，不引入数值搜索。
4. **替换语义**：adapt_train 只"替换" `train_df` / `sample_weight` / `adapt_train_spec`，不做就地修改 → v8 快照-回滚天然覆盖，无需新机制。
5. **失败一律降级 no-op**：任何 v9 模块的异常/数据不足都返回降级 Outcome 或空文本，主流程不崩。
6. **审计即事实**：adapt_train spec 进入 `Recipe` 与每轮审计；建议器只读内存 `credit_log`，不新增存储格式。

---

## 2. 总体架构改动

```
Orchestrator
 ├─ _produce_plan ──► prompts.orchestrator_user(state, ..., credit_text, advice_text)   # v9：+advice_text
 │                      └─ Orchestrator._advice_text()  ◄── credit_log 统计（确定性）
 ├─ delegate(Adapt(mode=adapt_train)) ──► AdaptAgent._run_adapt_train(context, params)  # v9：真实现
 │                      └─ data/adapt_train.py（切窗/加权纯函数）
 ├─ run(): needs_refit 增加 adapt_train → _refit_and_eval（训练输入已被 adapt_train 替换）
 └─ 审计: Recipe.adapt_train（新增字段）随 persist_round 落盘

experiments/_common.py ──► run_static_reweight / run_static_calibrate（确定性静态基线）
experiments/run_ablation.py ──► 行序: hpo_only, reweight_only, calibrate_only, rules_only, rules_retrieval, full
experiments/report_converge.py（新）──► logs/.suite/converge_*.json + logs/converge_*/ → docs/收敛实验报告.md
```

新增组件只有 2 个文件（`data/adapt_train.py`、`experiments/report_converge.py`）+ 1 个模块（`knowledge/rules.py` 增 1 个分支）；其余全部是既有文件的增量改动。

---

## 3. Adapt(adapt_train) 完整实现

### 3.1 语义与子方法

`Adapt(mode=adapt_train)` 针对**概念漂移**（P(y|x) 变化），提供两个确定性子方法（`sub_method`）：

| 子方法 | 机制 | 生效路径 | 对应漂移 |
|---|---|---|---|
| `window` | 把 `train_df` 替换为按 `issue_d` 取的**最近 N 天 / 最近 f 比例**子集，下次 refit 在该子集上重训 | 替换 `context["train_df"]`，由编排器 `_refit_and_eval` 训练 | 概念漂移（近期关系） |
| `weight` | 保留全量 `train_df`，叠加**近期加权**（时间衰减，半衰期更短，默认 90d），与既有权重相乘后归一 | 替换 `context["sample_weight"]`，由 `_refit_and_eval` 训练生效 | 概念漂移（软版本） |

与 v8 `reweight` 的边界：`reweight` 修的是**协变量漂移**（权重对齐 validation 分布，time_decay/density_ratio）；`adapt_train(weight)` 修的是**概念漂移**（短半衰期强调近期样本）。实现上复用同一 `sample_weight` 通道（单一事实源），语义区分记录在 spec 与审计中。

### 3.2 新增确定性模块 `src/acrm/data/adapt_train.py`

| 函数/类 | 签名 | I/O | F（失败处理） |
|---|---|---|---|
| `slice_recent_window` | `(train_df, window_days=None, window_frac=None) -> tuple[df \| None, dict]` | train_df + 窗口参数 →（子集, meta） | 无 `issue_d` 列 / 空帧 / 切片为空 → `(None, {"reason": ...})`，不抛 |
| 同上 | 切片算法：`cutoff = max(issue_d) - window_days 天`，`sliced = df[issue_d >= cutoff]`（`window_days` 优先）；否则 `n_keep = ceil(len * frac)`，按 `issue_d` 升序 mergesort 后取尾部 `n_keep` 行 | meta 含 `cutoff / n_before / n_after / days_covered` | `window_frac` 非法（≤0 或 >1）→ `(None, {"reason": "invalid_frac"})` |
| `recent_decay_weights` | `(train_df, half_life_days) -> np.ndarray \| None` | train_df → 权重数组 | 无 `issue_d` / 全 NaT → `None`（调用方 no-op） |
| `combine_weights` | `(w_base, w_new) -> np.ndarray` | 两个等长数组 → 相乘后 `normalize_weights` | 长度不符 / 任一为 None → 返回另一侧或全 1 |

纯函数、无全局状态；`normalize_weights` / `time_decay_weights` 复用 `src/acrm/data/reweight.py` 现有实现（签名不变）。

### 3.3 `AdaptAgent._run_adapt_train` 改造（`src/acrm/agents/adapt.py`）

| 项 | 内容 |
|---|---|
| 签名 | `_run_adapt_train(self, context: dict, params: dict) -> Outcome`（由 `execute` 传入 `_filter_params(config, ADAPT_TRAIN_KEYS)`） |
| `ADAPT_TRAIN_KEYS` | `("sub_method", "window_days", "window_frac", "half_life_days", "mode")`（新增模块级常量，与 `REWEIGHT_KEYS`/`CALIBRATE_KEYS` 同风格） |
| 门控 | `if not (settings.V9_ENABLED and settings.ADAPT_TRAIN_ENABLED): return 旧桩 Outcome`（flag `adapt_train_stub`，**v8 行为原样保留**） |
| `sub_method` 缺省 | `settings.ADAPT_TRAIN_MODE`（默认 `window`）；非法值回退 `window`（`normalize_sub_method` 纯函数，可单测） |
| window 分支 | ① `slice_recent_window(train_df, window_days, window_frac)`；② 不足 `ADAPT_TRAIN_MIN_SAMPLES` 或 `y` 单类 → 降级 no-op；③ 成功 → `context["train_df"] = sliced`（替换语义）、`context["adapt_train_spec"] = {...}`；④ 若既有 `sample_weight` 与新 train_df 长度不符 → `context["sample_weight"] = None` 并置 flag `weight_reset`（防止旧权重错位进 refit，`lgbm.train` 对长度不符权重会忽略并告警，此处主动清理避免依赖告警路径） |
| weight 分支 | ① `recent_decay_weights(train_df, half_life_days)`；② `combine_weights(context["sample_weight"], w_new)`；③ 成功 → `context["sample_weight"] = w`、写 `adapt_train_spec`；④ `recent_decay_weights` 返回 None → 降级 no-op |
| O | `Outcome(updated_metrics={"adapt_train_sub": sub, "n_train_after": int, ...}, diagnostic_flags={"adapt_train_applied": True, ...}, detail="Adapt(adapt_train/window): ...")`；detail 报告切窗前后样本数与时间覆盖 |
| F | 任何异常被 `execute` 的既有 try/except 捕获 → `Outcome(diagnostic_flags={"adapt_failed": True, ...})`，状态不变；降级不抛 |

**永不读取 `val_df`/`test_df` 参与切窗**：窗口只由 `train_df` 的 `issue_d` 决定（validation 仅在其后的 refit 评估中使用，test 物理隔离不变量 INV-1 不变）。

### 3.4 编排器集成（`src/acrm/orchestrator.py`）

| 改动 | 签名/位置 | I/O | F |
|---|---|---|---|
| `run()` needs_refit | `if a_t.agent == AgentType.ADAPT and self._action_mode(plan) in ("cohort", "reweight", "adapt_train")` | — | adapt_train 执行后必然 refit（训练输入已被替换） |
| `_score_candidate` | refit 条件 mode 元组加 `"adapt_train"` | Plan → score | 同现有降级（report 缺失 → None） |
| `_normalize_params` | adapt_train 白名单 `("sub_method", "window_days", "window_frac", "half_life_days", "mode")` | Plan → dict | 非法键剔除（既有逻辑） |
| `_SNAPSHOT_FIELDS` | 追加 `"adapt_train_spec"` | — | 回滚时整单恢复（`train_df`/`sample_weight` 已在快照内） |
| `load_context` | context 初始化 `"adapt_train_spec": {}` | — | 旧轨迹/审计不含该键，读回默认 `{}` |
| `_current_recipe` | `Recipe(..., adapt_train=dict(self.context.get("adapt_train_spec") or {}))` | — | 非法类型回 `{}` |
| credit/stall | 无新增机制：adapt_train 自动获得独立 `(action="Adapt", mode="adapt_train", params)` 抑制键，负贡献/空转抑制与兜底复用 v8 §7.2 | — | — |

### 3.5 护栏适配（`src/acrm/knowledge/rules.py`）

`validate()` 的 `Adapt(mode=adapt_train)` 分支（现仅做 mode 白名单）追加：

| 检查 | 条件 | 违规类型 | 说明 |
|---|---|---|---|
| OBS_WINDOW | `config.window_days` 存在且 `> cfg.max_obs_window_days` | `RuleType.OBS_WINDOW` | 构造 `Plan(action=ADAPT, config={"obs_window": int(window_days)})` 复用 `_check_obs_window`；`int()` 转换 try/except 包裹，非法值（如 `"abc"`）→ OBS_WINDOW 违规（message 注明非法窗口值），**不抛异常** |
| 参数合法性 | `window_frac` 存在且不在 (0,1] | `RuleType.OBS_WINDOW`（detail 注明 invalid_frac） | frac 以样本数表达，无天数语义，但仍需防 0/负值 |
| LEAKAGE | 不新增检查 | — | adapt_train 的 config 只含窗口/权重参数，不含特征提名与 cohort 字段；`_collect_feature_names`/`_collect_fields` 对其自然为空，泄露面不扩大 |

执行侧兜底（agent 内）：切片过小/单类降级 no-op（见 3.3），与规则层形成双保险。

### 3.6 与 recipe/审计的集成（`src/acrm/types.py`）

| 改动 | 内容 | F |
|---|---|---|
| `Recipe` 新增字段 | `adapt_train: dict = field(default_factory=dict)`（置于 `prefilter` 之后） | 默认值保证旧 JSON 反序列化 |
| `recipe_from_dict` | 读取 `d.get("adapt_train")`，非 dict → `{}` | 宽容缺字段（既有风格） |
| `recipe_to_dict` | 无改动（`to_jsonable` 通用处理） | — |
| 审计 | `persist_round(..., extra={"recipe": ...})` 自动携带 adapt_train spec；`credit.jsonl` 格式不变 | — |

---

## 4. credit 驱动的确定性动作建议器

**定位**：不是 BO/bandit，不训练模型、无新依赖；只把 v8 已有 `credit_log` 的统计摘要 + 1 条确定性推荐注入编排器 prompt，供 LLM 参考（**非强制路由**，最终计划仍走 fusion 校验 + canonical 化 + 抑制）。

### 4.1 统计与推荐（`src/acrm/orchestrator.py` 新增私有方法）

| 方法 | 签名 | I/O | F |
|---|---|---|---|
| `_advice_stats` | `(self) -> list[dict]` | 最近 `CREDIT_ADVICE_WINDOW` 条 `credit_log` → 按 `(action, mode)` 聚合 `[{"action","mode","n","accepted","accept_rate","mean_delta","last_delta"}]`（按 `mean_delta` 降序输出） | 空/异常 → `[]`；非法条目跳过 |
| `_advice_recommend` | `(self, stats) -> str \| None` | 纯函数（staticmethod 风格，可单测）：候选 = `n >= CREDIT_ADVICE_MIN_COUNT` 且 `mean_delta > 0` 且对应 `(action.value, mode)` 不在 `banned_keys`/未 `stalled`（stall 判定复用 `stall_counts >= STALL_PATIENCE`）；排序 `(mean_delta desc, n desc, action asc, mode asc)` → 返回 `"Adapt(mode=reweight)"` 形式字符串 | 无候选 → `None`（prompt 只给统计不给推荐） |
| `_advice_text` | `(self) -> str` | `not (v8_enabled and v9_enabled) or not CREDIT_ADVICE_ENABLED or legacy_actions` → `""`；否则 `prompts.advice_block(self._advice_stats(), rec)` | 任何异常 → `""`（绝不阻断规划） |

**确定性**：同一份 `credit_log` + 同一 ban/stall 状态 → 恒同输出；不调用 LLM。

### 4.2 prompt 注入（`src/acrm/llm/prompts.py`）

| 改动 | 签名 | I/O | F |
|---|---|---|---|
| 改 `orchestrator_user` | `(..., credit_text="", legacy_actions=False, advice_text="")`（新 kwarg 追加在尾部，位置参数兼容） | advice_text 非空时在 credit 块后追加 | 空 → 不追加块（旧调用方零改动） |
| 新增 `advice_block` | `(stats: list[dict], recommended: str \| None) -> str` | 渲染：`【近期动作统计（validation）】` + 每行 `Adapt(reweight): n=3, accept=2/3, meanΔ=+0.004, lastΔ=-0.001` + 可选 `建议下一步动作类型：X（基于近期统计，仅供参考，非强制）` | stats 空 → `""` |

注入点：`Orchestrator._generate_plan` 组装 user prompt 时追加 `advice_text=self._advice_text()`（与 `credit_text` 并列，同一调用）。

### 4.3 边界与守恒

- 建议器**不**改变 `_produce_plan` 的重提示/兜底/抑制顺序（v8 §7.2 逻辑不动）。
- `V8_ENABLED=0` → `_credit_text()` 已返回 ""，v9 的 `_advice_text()` 同样返回 ""（prompt 与 v7 一致）。
- `LEGACY_ACTIONS=1` → 建议器关闭（保持 v7 prompt 形态）。
- 新配置见 §8；默认开启但零成本（每轮一次 O(credit_log) 聚合，≤200 条）。

---

## 5. 消融新增静态基线档

**定位**：在 `run_ablation.py` 的 HPO-Only 与三档 agent 之间插入两个**确定性**档位，回答"不跑 agent、只用漂移适应原语能到多少"（优化规划 §1.1 的强静态基线）。选择只看 validation；test 只在档位收尾一次性评估用于报告，不参与选择。

### 5.1 `experiments/_common.py` 新增函数

| 函数 | 签名 | I/O | F |
|---|---|---|---|
| `run_static_reweight` | `(train_df, val_df, test_df, feature_cols, seed=42) -> dict` | ① 对 `method ∈ ("time_decay", "density_ratio")`：`Reweighter(method, half_life=settings.REWEIGHT_HALF_LIFE_DAYS, clip=settings.REWEIGHT_CLIP).fit(train_df, ref_df=val_df if density_ratio else None)` → `lgbm.train(train_df, feature_cols, "y", valid_df=..., strategy="base", sample_weight=w)` → `compute_eval_report(model, train_df, val_df, ...)`；② 按 **validation KS** 选最优（并列按固定顺序 time_decay → density_ratio）；③ 若 `test_df` 非 None：对选中模型一次性 `compute_eval_report(model, train_df, test_df, ..., eval_name="test")`，把 `ks_test/auc_test/psi_test/bad_rate_test` 写入 report；④ 返回行 dict（字段与 `run_hpo_only` 同构：`name="reweight_only", rounds=1, ks_train/ks_oot/psi_oot/gap/ks_val/strategy="base"/report`，额外 `reweight_method` 与 `selection_detail`） | 单个 method 估计失败（`rw.failed`）→ 跳过该候选；全部失败 → 回退无权重 base 训练并在 `selection_detail` 注明；异常不外抛 |
| `run_static_calibrate` | `(train_df, val_df, test_df, feature_cols, seed=42) -> dict` | ① 训练 base 模型（无权重）一次；② 候选方法：`isotonic`（恒可用）；`settings.CALIBRATE_TARGET_PREVALENCE` 非空时追加 `prior(target=该值)`；③ 各候选在 validation 上拟合 `calib.fit_calibrator(method, val_scores, y_val, target_prevalence=...)`，按 **validation KS** 选优（单调校准 KS 并列，按固定顺序 isotonic → prior tie-break）；④ test 一次性评估：report 写 `ks_test/auc_test/.../ks_test_calibrated`（选中 calibrator 过 `metrics.ks.calibrated_ks`）；⑤ 返回行 dict：`name="calibrate_only"`，额外 `calibrate_method` 与说明 | 拟合失败/样本 < `CALIBRATION_MIN_SAMPLES` → 恒等回退（flag）；test 不可用 → 字段留 None |

**前置说明（写入报告脚注）**：单调校准（isotonic/prior）不改变排序 → `ks_val` 与未校准相同属**预期**；`calibrate_only` 的价值体现在 `ks_test_calibrated` 与校准后概率质量，不能当作 KS 提升来源（TRD_v8 §8.3 口径延续）。

### 5.2 `experiments/run_ablation.py`

| 改动 | 位置 | 内容 | F |
|---|---|---|---|
| 主流程 | `[2/2]` HPO 行之后、三档 agent 之前 | `rows.append(_common.run_static_reweight(train_df, val_df, test_df, feature_cols))`；`rows.append(_common.run_static_calibrate(...))`（`test_df` 来自既有 `split_oot_df`，此前已切好未使用） | 静态档异常 → 捕获后追加 `{"name": ..., "error": str}` 行，不阻断 agent 档 |
| CLI | `parse_args` | 新增 `--skip-static`（跳过静态档，复现 v8 行为） | — |
| 输出 | `ablation_results.json` / `05_消融报告.md` | 行序：`hpo_only, reweight_only, calibrate_only, rules_only, rules_retrieval, full` | — |

### 5.3 `experiments/report.py`

| 改动 | 内容 | F |
|---|---|---|
| `DEFAULT_KEYS` | 追加 `"reweight_only", "calibrate_only"`（位于 `"hpo_only"` 之后） | 旧结果文件无这两行 → 不渲染（既有 `if k in by_name` 逻辑） |
| `render` | 行含非 None `ks_test` 时表格增加 `KS_test` 列（否则不增列，旧表不变）；∆ 列锚点仍为 `hpo_only` | 缺字段显示 `—`（既有） |
| 脚注 | 追加：静态档确定性、选择只看 validation、单调校准不改 KS、test 为一次性评估 | — |

---

## 6. converge 结果汇总工具

**定位**：v8 收敛实验（`run_suite.py step_converge`，正在跑）完成后一键出报告；纯只读，不改实验进程。

### 6.1 新增 `experiments/report_converge.py`

| 函数 | 签名 | I/O | F |
|---|---|---|---|
| `collect_event` | `(event_id, state_dir, logs_dir) -> dict` | ① 哨兵 `state_dir/converge_<event_id>.json` → `result/rounds/elapsed_s/target_ks/ks_trigger/ks_base/ks_oot/ks_train/psi_oot/gap/actions`；② 最新 `logs_dir/converge_<event_id>/trajectory_*.json`（按文件名时间戳取最新）→ 逐步 `state.ks_val`（**直接读原始 JSON**，不依赖 `load_trajectory`——其 `_from_dict` 不解析 v8 新字段）→ `best_ks_val = max(step.ks_val)`、`final_ks_val`、`rollback_count`（末步 state）、`rounds_since_best`（末步 state）、`accepted_rounds = sum(state.accepted is True)`；③ `final_test_eval.json` → `ks_test/auc_test/psi_test/ks_test_calibrated/bad_rate_test/test_size/test_available`；④ `credit.jsonl` → `n_credit / n_accepted / accept_rate / mean_delta` | 某文件缺失/损坏 → 对应字段 `None`（渲染为 `—`），不抛 |
| `render_md` | `(rows: list[dict]) -> str` | Markdown：① 主表：`事件 | result | rounds | best_KS_val | final_KS_val | KS_test | KS_test_cal | bad_rate_test | rollback | rounds_since_best | elapsed_s`；② 信用摘要表：`事件 | credit 条数 | accepted | accept_rate | meanΔ`；③ 脚注：validation/test 口径、prevalence 风险、patience 语义（`rounds_since_best` 为末值） | rows 空 → 提示文本 |
| `main` | CLI：`--state-dir`（默认 `logs/.suite`）、`--logs-dir`（默认 `logs`）、`--events`（逗号分隔，默认三事件）、`--out`（默认 `docs/收敛实验报告.md`）、`--stdout` | 写文件 + 可选打印 | 无任何 converge 哨兵 → 打印"收敛实验未完成/无哨兵"并退出 0；单事件处理异常 → 跳过并在文末列 warning，不阻断其他事件 |

### 6.2 数据可得性（已核实现有产物）

- 哨兵 summary：`logs/.suite/converge_structural_0.json` 已含 `result/rounds/elapsed_s/...`（`ks_oot` 在 finalize 后 = test 口径）。
- trajectory `steps[].state` 已含 `ks_val/rollback_count/rounds_since_best/accepted`（v8 落盘字段）。
- `logs/converge_*/final_test_eval.json` 与 `credit.jsonl` 已存在（structural_0 已产出，可作真实验证样例）。

### 6.3 `experiments/run_suite.py`（可选收口）

- `STEPS` 增加 `"converge_report": ...`：调用 `report_converge.main` 等价逻辑（导入 `render_md/collect_event`），使套件跑完 converge 后自动出报告。哨兵命名 `converge_report.json`。F：报告失败不影响既有 step 状态。

### 6.4 运行方案（本轮只设计，不执行）

1. 等 `step_converge` 三事件哨兵齐（`converge_structural_0/behavioral_0/mild_stable_0.json`）。
2. `python3 -m experiments.report_converge --stdout` → 人工核对数值与 `round_*.json` 一致。
3. `python3 -m experiments.report_converge` → 落盘 `docs/收敛实验报告.md`。
4. （可选）ablation 静态档：`python3 -m experiments.run_ablation --scenario mild_stable_0 --subset 50000 --tmax 8`（不跑 80 轮）。

---

## 7. 文件 + 类/函数级改动清单

> 约定同 TRD_v8 §9：`I` = 输入，`O` = 输出，`F` = 失败处理。签名与 v8 代码逐一核对过（见 §16 附录对照）。

### 7.1 `src/acrm/types.py`

| 改动 | 签名 / 字段 | I/O | F |
|---|---|---|---|
| `Recipe` 加字段 | `adapt_train: dict = field(default_factory=dict)` | — | 默认值，旧 JSON 兼容 |
| `recipe_from_dict` | 读取 `adapt_train` | dict | 非 dict/缺失 → `{}` |
| 其余 | 无改动（枚举/State/MetricReport/CreditEntry 不变） | — | — |

### 7.2 `src/acrm/data/adapt_train.py`（新增）

见 §3.2 表格。

### 7.3 `src/acrm/agents/adapt.py`

| 改动 | 签名 | I/O | F |
|---|---|---|---|
| 新增常量 | `ADAPT_TRAIN_KEYS = ("sub_method", "window_days", "window_frac", "half_life_days", "mode")` | — | — |
| 新增 `normalize_sub_method` | `(sub) -> str`（window\|weight，非法回退 settings 默认） | — | 纯函数 |
| 改 `execute` | adapt_train 分支改传 `_filter_params(config, ADAPT_TRAIN_KEYS)` | config → params | 既有 try/except 不变 |
| 重写 `_run_adapt_train` | `(self, context, params) -> Outcome`，见 §3.3 | context → Outcome | 门控关闭 → 旧桩；失败 → no-op + flag |

### 7.4 `src/acrm/orchestrator.py`

见 §3.4 与 §4.1 表格。汇总：`run()` needs_refit、`_score_candidate`、`_normalize_params`、`_SNAPSHOT_FIELDS`、`load_context`（context 键）、`_current_recipe`、新增 `_advice_stats/_advice_recommend/_advice_text`、`_generate_plan`（传 advice_text）。

### 7.5 `src/acrm/llm/prompts.py`

| 改动 | 签名 | I/O | F |
|---|---|---|---|
| 改 `orchestrator_user` | 尾部加 `advice_text: str = ""` | str | 空不追加 |
| 新增 `advice_block` | `(stats, recommended) -> str` | — | 空返回 "" |
| 改 `adapt_system` / `adapt_user` 的 adapt_train 分支 | 由"桩：请改选其他动作"改为真实 schema（`{"sub_method": "window|weight", "window_days": int, "window_frac": float, "half_life_days": int}`；说明约束：window_days ≤ max_obs_window_days、切片最小样本） | — | 签名不变（`adapt_system(mode, cfg=None)`） |

### 7.6 `src/acrm/knowledge/rules.py`

见 §3.5。仅 `validate()` 内 adapt_train 分支追加窗口检查；`_check_obs_window` 本体不动。

### 7.7 `config/settings.py`

见 §8 新配置表（全部 `os.getenv` 带默认，不改 `/root/.env`）。

### 7.8 `experiments/_common.py`

见 §5.1（新增 `run_static_reweight` / `run_static_calibrate`）；既有 `split_oot_df/run_hpo_only/run_orchestrator` 不改。

### 7.9 `experiments/run_ablation.py`

见 §5.2。

### 7.10 `experiments/report.py`

见 §5.3。

### 7.11 `experiments/report_converge.py`（新增）

见 §6.1。

### 7.12 `experiments/run_suite.py`

| 改动 | 内容 | F |
|---|---|---|
| `STEPS` 注册 `converge_report` | 见 §6.3 | 报告失败不影响既有 step |

---

## 8. 配置项

| 配置 | 默认 | 说明 |
|---|---|---|
| `V9_ENABLED` | `1` | v9 总开关；0 = 全部 v9 行为关闭（adapt_train 回桩、建议器关闭、ablation 不加静态档） |
| `ADAPT_TRAIN_ENABLED` | `0`（**维持 v8 默认，不改**） | adapt_train 单点开关；v9 实现生效需 `V9_ENABLED=1 且 ADAPT_TRAIN_ENABLED=1`。默认关闭保 112 测试与 v8 smoke 行为不变；实验按需 env/CLI 开启 |
| `ADAPT_TRAIN_MODE` | `window` | 默认子方法 `window|weight` |
| `ADAPT_TRAIN_WINDOW_DAYS` | `365` | window 子方法默认窗口天数 |
| `ADAPT_TRAIN_WINDOW_FRAC` | `None`（env 空串→None） | 默认窗口比例（0<f≤1）；与 WINDOW_DAYS 同时给出时 days 优先 |
| `ADAPT_TRAIN_MIN_SAMPLES` | `500` | 切片最小样本；不足降级 no-op |
| `ADAPT_TRAIN_HALF_LIFE_DAYS` | `90` | weight 子方法时间衰减半衰期（短于 reweight 默认 180，体现"近期强调"） |
| `CREDIT_ADVICE_ENABLED` | `1` | 动作建议器开关（仍受 V8/V9 总门控） |
| `CREDIT_ADVICE_WINDOW` | `20` | 统计最近 N 条 credit |
| `CREDIT_ADVICE_MIN_COUNT` | `2` | 参与推荐的最少尝试次数 |

优先级：CLI（实验脚本）> 环境变量 > `settings.py` 默认。生产 `/root/.env` 不修改。

---

## 9. 兼容与迁移

### 9.1 开关矩阵

| 行为 | `V8_ENABLED=1, V9_ENABLED=1` | `V9_ENABLED=0` | `V8_ENABLED=0` |
|---|---|---|---|
| `Adapt(adapt_train)` | 按 §3.3 真实现（且 `ADAPT_TRAIN_ENABLED=1` 时） | v8 桩行为 | v8 桩行为（legacy prompt 不含 Adapt） |
| 动作建议器 prompt | 注入统计+推荐 | 不注入（advice_text=""） | 不注入（credit/advice 均空） |
| ablation 静态档 | 默认加入（`--skip-static` 可关） | 不加入 | 不加入 |
| converge 汇总工具 | 可用（纯只读，与开关无关） | 可用 | 可用 |
| rules 窗口检查 | 对 adapt_train 生效 | 仅当出现含 `window_days` 的 adapt_train plan（正常流程不产生） | 不触发 |

### 9.2 数据/日志

- 旧 `Recipe` JSON：缺 `adapt_train` → `{}`（`recipe_from_dict` 宽容）。
- 旧 trajectory / `round_*.json` / `credit.jsonl` / `final_test_eval.json`：**格式零改动**，汇总工具按"缺字段 → `—`"读取。
- `load_trajectory` 现状：可加载旧轨迹但 `_from_dict` 不解析 `ks_val` 等 v8 字段（本轮不修，汇总工具直接读原始 JSON 绕开；记入技术债 §14）。
- `orchestrator_user` 新 kwarg 有默认值 → 旧测试/旧调用零改动。

### 9.3 行为差异（显式告知）

- `ADAPT_TRAIN_ENABLED` 打开后，LLM 可能选择 adapt_train；其为确定性动作且受快照-回滚、credit 抑制、patience 约束，风险有界。
- ablation 报告新增两行与可选 `KS_test` 列；`∆KS` 锚点仍为 HPO-Only，不变。
- `calibrate_only` 的 `ks_val` 预期与未校准相同（单调校准不变性），报告脚注说明。

---

## 10. 测试计划

### 10.1 回归基线

- `python3 -m pytest tests/ -q`：**112 passed（v8 基线，已于 dd63faa 后复跑确认）+ 新增 ≥14 全绿**。
- `python3 -m compileall src experiments config` 通过。
- v8 的 `test_mode_dispatch_stub_and_cohort`（adapt_train 桩断言）依赖 `ADAPT_TRAIN_ENABLED` 默认 0 → **不改该测试**，默认配置下 stub 路径保持。

### 10.2 新增测试清单（18 个，列名与断言要点，不写代码）

| 文件 | 用例 | 断言要点 |
|---|---|---|
| `test_v9_adapt_train.py` | 1 `test_window_days_selects_recent` | window_days=30：`train_df` 全部 `issue_d ≥ max-30d`；长度收缩；flag `adapt_train_applied=True`；spec 落 `context["adapt_train_spec"]` |
| 同上 | 2 `test_window_frac_selects_tail` | frac=0.5：长度 = ceil(n*0.5)；保留的是按 issue_d 排序后的尾部（最近）样本 |
| 同上 | 3 `test_window_too_small_degrades_noop` | 切片 < `ADAPT_TRAIN_MIN_SAMPLES` → `train_df` 不变（同一对象）、flag `adapt_train_failed=True`、detail 含原因 |
| 同上 | 4 `test_window_single_class_degrades_noop` | 切片后 y 单类 → 不替换状态 |
| 同上 | 5 `test_weight_combines_with_existing` | 既有权重 × 近期衰减 → 长度不变、均值≈1（normalize）、近期样本合成权重 ≥ 远期 |
| 同上 | 6 `test_window_resets_stale_sample_weight` | 既有长度不匹配的 `sample_weight` + window 切片 → `sample_weight` 置 None + flag `weight_reset` |
| 同上 | 7 `test_refit_uses_adapted_train` | delegate(adapt_train) + `_refit_and_eval()` → report 以切片重训（`report.sample_sizes["train"]` = 切片大小） |
| 同上 | 8 `test_snapshot_rollback_restores_train` | 编排器级：adapt_train 后 `_restore(best_snapshot)` → `train_df` 长度/内容恢复、`adapt_train_spec` 恢复 |
| 同上 | 9 `test_stub_when_disabled` | `ADAPT_TRAIN_ENABLED=0`（及 monkeypatch `V9_ENABLED=0`）→ flag `adapt_train_stub=True`，状态不变（v8 兼容） |
| 同上 | 10 `test_recipe_adapt_train_roundtrip` | `recipe_to_dict/from_dict` 含 `adapt_train`；旧 recipe dict（无该键）→ `{}` |
| `test_v9_rules.py` | 11 `test_window_days_over_limit_violation` | `window_days > max_obs_window_days` → OBS_WINDOW 违规；非法字符串窗口值 → 违规而非抛异常 |
| 同上 | 12 `test_valid_adapt_train_plan_passes` | 合法 window/frac/weight plan → validate 无新增违规；LEAKAGE 检查照常通过 |
| `test_v9_advice.py` | 13 `test_advice_stats_and_recommend` | 构造 credit_log（某 key 3 次、2 接受、meanΔ>0）→ 统计正确；推荐返回该 `(action, mode)`；并列时按固定顺序 |
| 同上 | 14 `test_advice_excludes_banned_stalled_lowcount` | banned_keys / stall_counts 命中的 key 不被推荐；`n < CREDIT_ADVICE_MIN_COUNT` 不推荐；无候选 → None |
| 同上 | 15 `test_advice_text_gating_and_render` | `V9_ENABLED=0` / `LEGACY_ACTIONS=1` → `_advice_text()==""`；开启时 prompt 含"建议"块；`advice_block([], None)==""` |
| 同上 | 16 `test_orchestrator_user_advice_kwarg` | `advice_text="X"` → 输出含 X；缺省 → 与 v8 输出逐字节一致（向后兼容） |
| `test_v9_static_baselines.py` | 17 `test_run_static_reweight_row` | 合成帧：row.name=="reweight_only"、`ks_val` float、`reweight_method ∈ {time_decay, density_ratio}`、给 test_df 时 `report.ks_test` 非 None；两方法 val KS 并列时选 time_decay（固定顺序） |
| 同上 | 18 `test_run_static_calibrate_row_and_report` | row.name=="calibrate_only"、`calibrate_method` 默认 isotonic、`ks_val` == 未校准 KS（单调不变性）、`ks_test_calibrated` 非 None；`report.render` 含新增行名与 `KS_test` 列 |
| `test_v9_report_converge.py` | 19 `test_collect_from_synthetic_files` | tmp 目录伪造哨兵/trajectory/final_test_eval/credit.jsonl → 字段抽取正确（best/final ks_val、rollback、accept_rate） |
| 同上 | 20 `test_collect_missing_files_and_render` | 缺全部文件 → 字段 None、不抛；render 输出含表头与 `—`；rows 空 → 提示文本 |

（合计 20 个；AC 要求 ≥14。）

### 10.3 集成 / smoke

- **离线**：`pytest -q tests/test_v9_*.py`。
- **假 LLM 全链路**：新增用例 7/8 已覆盖 delegate→refit→快照回滚链路；`ADAPT_TRAIN_ENABLED=1` + `_FakeClient` 跑 `test_v8_smoke` 风格小 tmax（≤3），确认审计含 `recipe.adapt_train`。
- **真实验证样例**：`logs/converge_structural_0/`（已有产物）直接喂 `report_converge`，核对 `best_ks_val/rollback/rounds_since_best` 与 `round_*.json` 抽查一致。
- **不跑**：80 轮长实验、BO/bandit。

---

## 11. 观测与日志字段

`round_<t>.json` 的 `recipe` 增加键（其余不变）：

```json
"recipe": {
  "...": "（v8 字段不变）",
  "adapt_train": {"sub_method": "window", "window_days": 365,
                   "n_before": 50000, "n_after": 18320, "days_covered": 365}
}
```

prompt 中新增块（审计 `llm_request` 可见）：

```
【近期动作统计（validation）】
Adapt(reweight): n=3, accept=2/3, meanΔ=+0.004, lastΔ=-0.001
TrainStrategist: n=2, accept=1/2, meanΔ=+0.001, lastΔ=+0.002
建议下一步动作类型：Adapt(mode=reweight)（基于近期统计，仅供参考，非强制）
```

`credit.jsonl` / `final_test_eval.json`：格式不变。

---

## 12. 回退方案

| 层级 | 操作 | 效果 |
|---|---|---|
| 运行时（总） | `V9_ENABLED=0` | adapt_train 回桩、建议器关闭、ablation 不加静态档；与 v8 行为完全一致 |
| 运行时（v8 总） | `V8_ENABLED=0` | 同上，且恢复 v7 语义（v8 §14 原样保留） |
| 运行时（单点） | `ADAPT_TRAIN_ENABLED=0` / `CREDIT_ADVICE_ENABLED=0` / `--skip-static` | 逐项关闭 |
| 代码层 | 删除 `adapt_train` 分支与 `_advice_text` 调用 | 回 v8 代码路径（无状态残留） |
| 数据层 | 新增字段全部带默认值；汇总工具只读 | 旧数据零迁移 |
| 生产配置 | 不触碰 `/root/.env` | 无生产副作用 |

回退验收：`V9_ENABLED=0` 下 112 旧测试 + v8 smoke 行为与 v8 一致。

---

## 13. 风险与技术债

1. **adapt_train 缩窗过拟合**：窗口过近 → 训练样本少、validation KS 可能上升但泛化差。缓解：`ADAPT_TRAIN_MIN_SAMPLES` + 窗口天数受 `max_obs_window_days` 约束 + accept/rollback + credit 抑制（负贡献两次即 banned）。
2. **`window` 与 `reweight` 叠加语义**：二者共用 `sample_weight` 通道，后执行的覆盖前者（window 重置、weight 相乘归一）；审计通过 recipe 双字段（`reweight` + `adapt_train`）可分辨实际生效链，但报告需说明"最后写入者生效"。
3. **建议器噪声**：`accept_rate` 样本少时推荐不稳定；`CREDIT_ADVICE_MIN_COUNT=2` + 仅推荐 `mean_delta>0` 的 key，且推荐不强制路由，最坏退化为无效文本。
4. **单调校准 KS 不变**：`calibrate_only` 在 KS 列上预计与 hpo_only 持平，报告必须靠脚注避免"静态档无效"的误读。
5. **技术债（遗留，不在本轮修）**：`memory/trajectory._from_dict` 不解析 v8 State 新字段（汇总工具以原始 JSON 绕开）；`ks_oot` 双语义问题延续 v8 口径。

---

## 14. 附录：关键接口签名（与 v8 现有代码逐一对照）

```python
# v8 现状（已核对，v9 不改签名）
def orchestrator_user(state, retry_msgs=None, few_shot_text="", history_text="",
                      credit_text="", legacy_actions=False) -> str            # v9 尾部加 advice_text=""
class AdaptAgent(Specialist):
    def execute(self, context: dict) -> Outcome                                # 不变
def time_decay_weights(dates, half_life_days: int = 180) -> "np.ndarray"       # adapt_train 复用
def normalize_weights(w) -> "np.ndarray"                                       # adapt_train 复用
def fit_calibrator(method: str, scores, y, target_prevalence=None)             # 静态基线复用
def compute_eval_report(model, train_df, eval_df, feature_cols,
                        eval_name: str = "val", y_col: str = "y") -> MetricReport  # 静态基线复用
def split_oot_df(oot_df, val_frac=None, min_split=None)                        # run_ablation 既有
def rules.validate(plan, ctx: dict) -> list                                    # 内部分支扩展，签名不变

# v9 新增
def slice_recent_window(train_df, window_days=None, window_frac=None) -> tuple
def recent_decay_weights(train_df, half_life_days: int) -> "np.ndarray | None"
def combine_weights(w_base, w_new) -> "np.ndarray"
def advice_block(stats: list, recommended: str | None) -> str
# agents/adapt.py
def normalize_sub_method(sub) -> str
ADAPT_TRAIN_KEYS = ("sub_method", "window_days", "window_frac", "half_life_days", "mode")
# orchestrator.py
def _advice_stats(self) -> list
def _advice_recommend(self, stats) -> str | None
def _advice_text(self) -> str
# experiments/_common.py
def run_static_reweight(train_df, val_df, test_df, feature_cols, seed=42) -> dict
def run_static_calibrate(train_df, val_df, test_df, feature_cols, seed=42) -> dict
# experiments/report_converge.py
def collect_event(event_id, state_dir, logs_dir) -> dict
def render_md(rows: list) -> str
```

所有新增函数遵循 v8 约定：**无全局可变状态、失败可降级、可 JSON 序列化、可单测**。
