# ACRM v9 · 产品需求文档（PRD_v9）

| 项 | 内容 |
|---|---|
| 文档名 | ACRM v9 产品需求文档 |
| 版本 | v9.0（Draft for Review） |
| 定位 | P1 剩余（adapt_train 完整实现）+ P2 剩余（静态基线档、credit 统计建议器）+ converge 结果汇总工具 |
| 事实来源 | `docs/优化规划.md`、`docs/PRD_v8.md`、`docs/TRD_v8.md`（v8 实现基线，提交 dd63faa） |
| 约束 | 只定需求与验收，不写实现代码；实现遵循 `docs/TRD_v9.md` |
| 关键前提 | 现有 112 个测试继续全绿；旧轨迹/审计/credit.jsonl 可读；生产 `/root/.env` 不动 |

---

## 1. 背景与问题

v8 已建立"validation 选择 + 接受/回滚 + patience + 信用分配"的最小闭环，但遗留四件事：

1. **漂移适应动作缺一块**：`Adapt(adapt_train)` 只有桩；针对概念漂移（P(y|x) 变化）的"近期窗口训练 / 近期加权训练"没有进入动作空间，闭环对概念漂移无杠杆。
2. **消融缺静态基线**：优化规划 §1.1 要求的强静态基线（reweight/calibrate 原语 + base 策略）未实现，无法回答"不跑 agent 能到多少"，三档 agent 的相对价值无从校准。
3. **控制器只有硬规则**：v8 的信用抑制是"封禁/空转跳过"式的负反馈，LLM 缺少正向的"近期哪个动作类型最有效"的统计参考。
4. **收敛实验无汇总**：正在跑的 v8 converge 实验（`run_suite step_converge`）完成后，没有工具把哨兵摘要 + 轨迹 + 信用日志一键汇成 markdown 报告。

---

## 2. 目标与成功定义

### 2.1 产品目标

1. **动作空间补全**：`adapt_train` 有完整确定性实现（window / weight 两个子方法），与 recipe/快照-回滚/信用抑制完全集成，失败降级 no-op。
2. **基线可对照**：ablation 报告新增 `reweight_only` / `calibrate_only` 两个确定性静态档，与 hpo_only/三档 agent 同表呈现；一切选择只看 validation。
3. **建议可解释**：编排器 prompt 注入近期 `(action, mode)` 统计与至多 1 条确定性推荐；无新依赖、不训练模型、不强制路由。
4. **报告一键出**：`report_converge` 工具从既有产物（哨兵 + trajectory + final_test_eval + credit.jsonl）生成 `docs/收敛实验报告.md`。
5. **兼容可退**：`V9_ENABLED=0` 单点关闭全部 v9 行为；`ADAPT_TRAIN_ENABLED` 默认维持 0，保证 v8 行为零变化。

### 2.2 成功定义（非目标口径）

- **工程成功**：AC-V9 全部可执行通过；112 旧测试 + ≥14 新增测试全绿；smoke/真实验证样例通过。
- **方法成功**：validation 口径上，adapt_train 的接受/回滚行为可审计、可复现；静态基线与 agent 档在同一张表内可直接对比。
- **不承诺**：不承诺 KS 提升（数据天花板见优化规划 §1.1）；不承诺 converge 实验结论（汇总工具只负责如实呈现）。

---

## 3. 用户与用户故事

| 角色 | 用户故事 |
|---|---|
| 风控建模师 | 作为建模师，我希望 adapt_train 能用最近 N 天/比例的样本重训或近期加权，以便闭环对概念漂移有确定性的应对动作，且回滚可完整恢复。 |
| 算法工程师 | 作为算法工程师，我希望消融报告里有 reweight_only/calibrate_only 静态基线，以便判断三档 agent 是否真的超越了"不用 LLM 的漂移适应原语"。 |
| 编排器维护者 | 作为维护者，我希望 prompt 里附带近期动作统计和一条确定性建议，以便 LLM 少走已被证明负贡献的路径，而不引入 BO/bandit 复杂度。 |
| 实验运营 | 作为实验运营，我希望 converge 跑完后一条命令生成 markdown 报告（KS_val/KS_test/rollback/patience），以便无需手工翻 JSON。 |
| 合规 / 模型风险 | 作为合规角色，我希望 adapt_train 的窗口/权重参数进入 recipe 与审计，以便每一步训练数据的选择可复现。 |

---

## 4. 范围（Scope）

### 4.1 In-Scope（本期必须交付）

1. `Adapt(adapt_train)` 完整实现：`sub_method ∈ {window, weight}`；window 按 `issue_d` 取最近 N 天/比例并替换 `train_df`（替换语义，快照可回滚）；weight 用短半衰期时间衰减叠加既有权重；OBS_WINDOW 护栏适配；最小样本/单类降级 no-op。
2. 消融静态基线档：`run_static_reweight` / `run_static_calibrate`（确定性，validation KS 选优，并列按固定顺序）；与 hpo_only/三档 agent 同表 + 脚注（单调校准不改 KS）。
3. credit 驱动动作建议器：`(action, mode)` 统计 + 至多 1 条确定性推荐注入 prompt；banned/stalled/低样本 key 不推荐；异常返回空文本。
4. converge 汇总工具：`experiments/report_converge.py`（哨兵 + trajectory + final_test_eval + credit.jsonl → `docs/收敛实验报告.md`）；`run_suite` 可选注册 `converge_report` step。
5. 配置与测试：TRD §10 新配置项；新增 ≥14 测试。

### 4.2 Out-of-Scope（本轮不做）

- BO/bandit/任何数值搜索库引入；动作推荐**不**强制路由。
- 分段模型 / ensemble / stacking；独立 hypothesis agent。
- 修改 v8 已有机制（切分、接受回滚、patience、抑制逻辑、`ks_oot` 双语义）。
- 80 轮长实验重跑（只设计 converge/ablation 的运行方案，见 TRD_v9 §6.4）。
- 修改 `/root/.env`、git 提交。
- 修复 `memory/trajectory._from_dict` 不解析 v8 字段的遗留问题（记入技术债，汇总工具绕开）。

---

## 5. 功能需求（v9-FR）

### v9-FR-1 adapt_train 完整实现

- `Adapt(mode=adapt_train, config={"sub_method": "window|weight", ...})`：
  - `window`：`train_df` 按 `issue_d` 取最近 `window_days` 天（或 `window_frac` 比例）替换；切片 < `ADAPT_TRAIN_MIN_SAMPLES` 或单类 → 降级 no-op（flag `adapt_train_failed`）；替换后与既有 `sample_weight` 长度不符时主动重置为 None（flag `weight_reset`）。
  - `weight`：短半衰期（默认 90d）时间衰减与既有权重相乘归一；无 `issue_d` → 降级 no-op。
- 执行后编排器必须 refit（needs_refit 含 adapt_train）；快照/回滚覆盖 `train_df/sample_weight/adapt_train_spec`。
- `Recipe` 新增 `adapt_train` 字段并随每轮审计落盘；`recipe_from_dict` 宽容缺字段。
- 门控：`V9_ENABLED=1 且 ADAPT_TRAIN_ENABLED=1` 才启用；否则保持 v8 桩行为（flag `adapt_train_stub`）。
- 护栏：`window_days > max_obs_window_days` 或非法参数 → Rule Stream OBS_WINDOW 违规（不抛异常）；LEAKAGE 面不扩大（config 不含特征/字段提名）。
- 切窗只读 `train_df.issue_d`，禁止读取 validation/test 参与窗口选择。

### v9-FR-2 静态基线档

- `reweight_only`：候选 {time_decay, density_ratio} + base 策略，全部确定性；validation KS 选优（并列按固定顺序）；test 一次性评估仅用于报告。
- `calibrate_only`：base 模型 + isotonic（默认；配置目标坏账率后纳入 prior 候选）；validation 选优；报告须注明单调校准不改变 KS。
- 两个档位失败不阻断 ablation 其余档位；行结构与既有行同构，进同一张报告表。

### v9-FR-3 动作建议器

- 统计最近 `CREDIT_ADVICE_WINDOW` 条 credit：按 `(action, mode)` 聚合 n / accept_rate / meanΔ / lastΔ。
- 推荐至多 1 条：`n ≥ CREDIT_ADVICE_MIN_COUNT` 且 `meanΔ > 0` 且未 banned/stalled；排序 `(meanΔ desc, n desc, action, mode)`；无候选只给统计。
- 注入 `orchestrator_user`（新 kwarg `advice_text`，默认 ""，向后兼容）；文案标注"仅供参考，非强制"。
- `V8_ENABLED=0` / `V9_ENABLED=0` / `LEGACY_ACTIONS=1` / `CREDIT_ADVICE_ENABLED=0` → 不注入。

### v9-FR-4 converge 汇总工具

- 输入：`logs/.suite/converge_<event>.json`、`logs/converge_<event>/trajectory_*.json`（取最新）、`final_test_eval.json`、`credit.jsonl`；**直接读原始 JSON**（不依赖 `load_trajectory`）。
- 输出：主表（result/rounds/best_KS_val/final_KS_val/KS_test/KS_test_cal/bad_rate_test/rollback/rounds_since_best/elapsed_s）+ 信用摘要表 + 口径脚注。
- 文件缺失/损坏 → 对应字段 `—`，不阻断；无哨兵 → 提示并退出 0。

### v9-FR-5 兼容与回退

- `V9_ENABLED=0`：adapt_train 回桩、建议器关闭、ablation 不加静态档；112 旧测试行为不变。
- 旧轨迹/审计/credit.jsonl/ablation_results.json：格式零改动，可读；单点开关 `ADAPT_TRAIN_ENABLED=0`、`CREDIT_ADVICE_ENABLED=0`、`--skip-static`。
- `/root/.env` 不改；仅 env/CLI 覆盖。

---

## 6. 非功能需求

| 编号 | 要求 |
|---|---|
| NFR-V9-1 | 新增逻辑确定性：同一输入恒同输出；adapt_train 切窗/加权与建议器可单测、可重放 |
| NFR-V9-2 | 失败可降级：切片过小/单类/无 issue_d/校准失败/文件缺失均 no-op 或 `—`，主流程不崩 |
| NFR-V9-3 | 选择口径守恒：窗口选择只用 train_df；静态基线选择只用 validation；test 仅一次性评估 |
| NFR-V9-4 | 审计可复现：adapt_train 参数进 Recipe/审计；建议文本可在 `llm_request` 审计中回放 |
| NFR-V9-5 | 成本可控：建议器每轮一次 O(credit_log) 聚合；静态基线每档 ≤3 次训练；无新增 LLM 调用；不引入新第三方依赖 |

---

## 7. 验收标准（可执行）

> 基线：`python3 -m pytest tests/ -q` 当前 **112 passed**（已于 v8 提交后复跑确认）。新增测试 ≥14（TRD_v9 §10.2 列出 20 个）。

### AC-V9-1 回归

- `python3 -m pytest tests/ -q`：**112 + N 全绿**，无 error（允许 warning）。
- `python3 -m compileall src experiments config` 通过。
- v8 既有 adapt_train 桩断言（`test_v8_adapt.py::test_mode_dispatch_stub_and_cohort`）不改且通过（依赖 `ADAPT_TRAIN_ENABLED` 默认 0）。

### AC-V9-2 adapt_train

- window/weight 两子方法在合成帧上：窗口选择取最近样本、长度与覆盖天数符合参数；weight 合成后均值≈1 且近期权重 ≥ 远期。
- 降级路径：切片 < min_samples、单类、无 issue_d → 状态不变 + flag；异常不抛出。
- 编排器链路：delegate(adapt_train) 后 refit 使用新 `train_df`（`report.sample_sizes["train"]` = 切片大小）；`_restore(best_snapshot)` 后 `train_df/adapt_train_spec/sample_weight` 恢复。
- `Recipe.adapt_train` 落盘并可 roundtrip；旧 recipe JSON 读回 `{}`。
- 门控：`ADAPT_TRAIN_ENABLED=0` 或 `V9_ENABLED=0` → 桩行为（flag `adapt_train_stub=True`）。

### AC-V9-3 护栏

- `validate()` 对 `window_days > max_obs_window_days` 的 adapt_train plan 返回 OBS_WINDOW 违规；非法窗口值返回违规而非抛异常。
- 合法 plan（window/frac/weight）无新增违规；泄露检查结果与 v8 一致。

### AC-V9-4 建议器

- 构造 credit_log：统计 n/accept_rate/meanΔ 正确；推荐满足约束（n≥min、meanΔ>0、非 banned/stalled）；并列时顺序确定。
- `advice_block([], None) == ""`；`orchestrator_user` 缺省 `advice_text` 输出与 v8 逐字节一致。
- `V9_ENABLED=0` / `LEGACY_ACTIONS=1` → `_advice_text()==""`。

### AC-V9-5 静态基线与报告

- `run_static_reweight/run_static_calibrate` 返回行含 `name/rounds/ks_val/strategy`；给 test_df 时 `report.ks_test` 非 None；`reweight_only` 并列时选 time_decay；`calibrate_only` 的 `ks_val` == 未校准 KS（单调不变性）且 `ks_test_calibrated` 非 None。
- `report.render` 含 `reweight_only/calibrate_only` 行与（有 ks_test 时）`KS_test` 列；旧四行结果渲染不变。

### AC-V9-6 converge 汇总与 smoke

- 用 `logs/converge_structural_0/` 真实产物跑 `python3 -m experiments.report_converge --stdout`：输出含 structural_0 的 result/rounds/best_KS_val/KS_test/rollback/rounds_since_best，且与 `round_*.json` 抽查一致。
- 空目录/缺文件：字段 `—`、退出码 0、不抛异常。
- smoke（可选，实现完成后执行）：`ADAPT_TRAIN_ENABLED=1` + 假 LLM 小 tmax 全链路，审计含 `recipe.adapt_train`；`V9_ENABLED=0` 复跑行为与 v8 一致。

---

## 8. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| adapt_train 缩窗导致过拟合 / validation 抖动 | 接受一个泛化差的"近期最优" | `ADAPT_TRAIN_MIN_SAMPLES` 下限 + `window_days ≤ max_obs_window_days` + accept/rollback + credit 负贡献封禁；test 只在 finalize 评估，不被噪声诱导 |
| window 与 reweight 叠加时权重通道冲突 | 旧权重错位进 refit 或语义混淆 | window 分支主动重置长度不符的 `sample_weight`（flag）；recipe 双字段可分辨生效链；TRD 明确"最后写入者生效" |
| 建议器在小样本上推荐不稳定 | 误导 LLM 重复低效动作 | `CREDIT_ADVICE_MIN_COUNT=2` + 仅推荐 meanΔ>0 + 非强制路由（LLM 可无视）；`CREDIT_ADVICE_ENABLED=0` 可关 |
| 单调校准 KS 不变被误读为"静态档无效" | 结论误传 | 报告脚注强制说明：`calibrate_only` 价值在 `ks_test_calibrated` 与概率质量 |
| 汇总工具读旧轨迹缺字段 | 报告列 `—` 误导为失败 | 缺字段统一渲染 `—` 并在脚注说明口径；真实产物已核实含所需字段 |
| 默认行为漂移影响 v8 用户 | 112 测试/生产行为变化 | `ADAPT_TRAIN_ENABLED` 默认维持 0；`V9_ENABLED=0` 一键全关；桩断言测试不改 |

---

## 9. 依赖与假设

- LightGBM / numpy / pandas / sklearn 环境可用（复用 v8 既有依赖，零新增）。
- converge 实验产物按 v8 格式落盘（哨兵 + trajectory + final_test_eval + credit.jsonl）——已在 `logs/converge_structural_0/` 核实。
- LLM 客户端可用（真实或假客户端）；建议器与静态基线**不依赖** LLM；不改 `/root/.env`，不引入数据库/外部服务。

---

## 10. 里程碑

| 里程碑 | 内容 | 退出条件 |
|---|---|---|
| M-v9-0 | 文档定稿（PRD_v9/TRD_v9/规划 v9 进度小节） | 本文评审通过 |
| M-v9-1 | types（Recipe.adapt_train）+ adapt_train 模块 + agent/编排器集成 + rules 护栏 | AC-V9-2/3 对应测试全绿；112 旧测试不破 |
| M-v9-2 | 动作建议器 + prompt 注入 | AC-V9-4 测试全绿 |
| M-v9-3 | 静态基线档 + report/run_ablation 集成 | AC-V9-5 测试全绿 |
| M-v9-4 | report_converge 工具 + run_suite 可选 step | AC-V9-6（真实产物验证）通过 |
| M-v9-5 | 收口：全量测试 + smoke（可选）+ 文档回填 | AC-V9 全绿 |
