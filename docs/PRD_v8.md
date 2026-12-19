# ACRM v8 · 产品需求文档（PRD_v8）

| 项 | 内容 |
|---|---|
| 文档名 | ACRM v8 产品需求文档 |
| 版本 | v8.0（Draft for Review） |
| 定位 | P0 时间外验证 + P2 最小闭环控制器；同时完成专家层收敛 |
| 事实来源 | `docs/优化规划.md`、`docs/PRD.md`、`docs/TRD.md`、`docs/HR修复报告.md`、`docs/05_消融报告.md`、现有 `src/acrm/` 与 `tests/` |
| 约束 | 本文只定需求与验收，不写实现代码；实现遵循 TRD_v8 |
| 关键前提 | 现有 82 个测试必须继续通过；旧轨迹/旧日志/旧报告可读；生产 `/root/.env` 不动 |

---

## 1. 背景与问题

### 1.1 现状

ACRM 复现已跑通六专家 + 三流 + Algorithm 1 主循环，但长跑与消融暴露三类问题：

1. **动作空间缺漂移适应杠杆**：DataSelect / FeatureSelect / FeatureFilter / TrainStrategist 主要做“模型/特征搜索”；真正能提升跨期 KS 的重加权、校准、近期适应没有进入动作空间。
2. **闭环不是优化器**：`best_report`、best-of-N 与部分评估仍围绕同一 OOT；没有独立 validation、接受/回滚、信用分配、patience，导致“在同一测试集反复取最大值”，running-best 前几轮后平台化。
3. **专家层空转**：ModelEval、Explanation 长期不改变模型；FeatureFilter 放松后基本空转；DataSelect 多数无变化或有害。六专家形态增加 LLM 成本与审计噪声，却没有对应收益。

### 1.2 本轮要解决什么

- 把“评估/解释”从**动作**降为**内部能力**，把“数据选择/特征过滤”收敛进新专家；
- 建立**只用 validation 做选择**的最小闭环：recipe 快照、接受/回滚、patience、信用分配、空转抑制；
- 先落地两个确定性漂移适应动作：`Adapt(mode=reweight)` 与 `Adapt(mode=calibrate)`，`adapt_train` 只留接口与桩；
- 所有旧动作名、旧轨迹、旧测试保持可用，并可一键回退。

---

## 2. 目标与成功定义

### 2.1 产品目标

1. **专家收敛**：对外可执行专家从 6 个收敛为 **3 个 + Terminate**（FeatureSelect / TrainStrategist / Adapt / Terminate）。
2. **选择无泄漏**：所有动作选择、best 追踪、best-of-N 只看 **validation**；**test 只在最终报告计算一次**。
3. **闭环可控**：每轮记录信用分配；Δks_val 超过阈值才接受，否则回滚到 best recipe；连续 K 轮无新 best 早停。
4. **动作有效**：`reweight` 与 `calibrate` 有确定性实现与开关；`adapt_train` 有接口与明确桩行为。
5. **兼容可退**：旧动作别名、旧轨迹、旧日志、旧测试不炸；提供 `--legacy-actions` 与总开关 `V8_ENABLED=0`。

### 2.2 成功定义（非目标口径）

- **工程成功**：验收标准全部可执行通过；82 旧测试 + 新增测试全绿；smoke 跑通；日志含 `ks_val` / `ks_test` / `credit`。
- **方法成功**：validation 上 running-best 不再“前几轮后完全平”，且能观察到 accept/rollback 与动作抑制真实发生；test 仅作最终一次性汇报，不参与调参。
- **不承诺**：本轮不承诺 test KS 超过 `ks_base`（该目标在 Lending Club 上大概率不可达，见 `优化规划.md`）；只承诺“选择口径正确、闭环可控、指标诚实”。

---

## 3. 用户与用户故事

| 角色 | 用户故事 |
|---|---|
| 风控建模师（模型 Owner） | 作为建模师，我希望系统只在 validation 上挑模型，最后给我一次 test 报告，以便我相信提升不是测试集调出来的。 |
| 合规 / 模型风险 | 作为合规角色，我希望每轮都能看到“动了什么、Δks_val 多少、是否接受/回滚、用了哪个模型”，以便审计闭环是否自洽。 |
| 开发者 / 维护者 | 作为维护者，我希望旧动作名、旧轨迹、旧测试仍能运行，并可用开关回退到 v7，以便渐进迁移。 |
| 算法工程师 | 作为算法工程师，我希望 Adapt 是单一专家、内部用 mode 区分 cohort/reweight/calibrate/adapt_train，以便后续扩展而不增加 agent 数量。 |

---

## 4. 范围（Scope）

### 4.1 In-Scope（本期必须交付）

1. **专家收敛为 3 + Terminate**：
   - `FeatureSelect`：吸收确定性 PSI/IV 预筛（原 FeatureFilter），再做 LLM 增量增删。
   - `TrainStrategist`：保留。
   - `Adapt`：单一专家，`mode ∈ {cohort, reweight, calibrate, adapt_train}`。
   - `ModelEval` / `Explanation`：不再作为动作；评估进 `_refit_and_eval`，解释进最终报告/审计。
2. **OOT validation/test 时间切分**：对 OOT 窗口按 `issue_d` 时间顺序切 validation（前段）/ test（后段）；选择只读 validation；test 只在最终报告一次。
3. **Recipe 状态与 best 快照**：保存/恢复 data recipe、feature set、model config、calibrator、reweight spec；维护 best-on-validation。
4. **接受/回滚**：`Δks_val > accept_delta` 且护栏通过才接受；否则回滚 best recipe；记录 `rollback_count`。
5. **Patience 早停**：连续 K 轮无新 best 停止（可配置）。
6. **信用分配日志**：每轮 `(round, action, mode, params, Δks_val, accepted, model_used)`；注入编排器 prompt；近期重复负贡献动作禁止/降权。
7. **空转动作抑制**：Adapt 子模式与 TrainStrategist 连续无提升则跳过。
8. **指标口径**：保留 `ks_oot`（test），新增 `ks_val`；同时报 KS / AUC / 校准后 KS 与 prevalence，并在报告说明风险。
9. **兼容与回退**：旧 `AgentType` / `ACTION_ENUM` 保留别名并打弃用提示；`--legacy-actions` 或 `V8_ENABLED=0` 可回退。

### 4.2 Out-of-Scope（本轮不做，留给 v9）

- BO / bandit 控制器、坐标下降/数值搜索器；
- LLM 假设生成器（独立 hypothesis agent）；
- 分段模型 / ensemble / stacking；
- `adapt_train` 的完整训练实现（只留接口 + 桩）；
- 重跑 80 轮长实验（本轮只做小 smoke；长实验另排）；
- 修改生产 `/root/.env`、提交 git、上线部署；
- 新增独立 agent（禁止用 3 个新 agent 替换旧 6 个）。

---

## 5. 功能需求（v8-FR）

### v8-FR-1 专家收敛映射

- 对外 canonical action：`FeatureSelect` / `TrainStrategist` / `Adapt` / `Terminate`。
- 旧名必须可用：
  - `DataSelect` → `Adapt(mode="cohort")`
  - `FeatureFilter` → `FeatureSelect(mode="prefilter")`（仅确定性预筛，不调 LLM）
  - `ModelEval` → 内部 `_refit_and_eval`（非独立动作）
  - `Explanation` → 内部最终报告/审计叙述（非独立动作）
- 旧名被使用时必须打 deprecation 日志；在 `--legacy-actions` 下保持旧枚举与旧执行路径。

### v8-FR-2 时间外 validation / test

- 输入：OOT 窗口 DataFrame（已按 `issue_d` 过滤）。
- 行为：按 `issue_d` 升序，前 `OOT_VAL_FRAC`（默认 0.5）为 validation，后段为 test；不随机、不重叠。
- 选择：`best_report`、best-of-N `_score_candidate`、接受/回滚、patience 全部只看 validation。
- 报告：test 只在 `_finalize` 调用一次 `_finalize_test_eval()`；结果写入最终报告与审计，不回流决策。
- 失败处理：OOT 样本不足以切两份时，`test_available=False`，validation 用全部 OOT，最终报告显式标注“test 不可用/未独立”，不得静默把 test 当 validation。

### v8-FR-3 Recipe 与 best 快照

- `Recipe` 至少包含：`cohort_spec`、`reweight`、`feature_cols`、`strategy`、`calibration`、`prefilter`、`recipe_id`、`round`。
- 每轮接受新 best 时保存快照：recipe 元数据 + 当前 model 引用 + validation report。
- 快照可恢复：至少恢复 `train_df` / `feature_cols` / `strategy` / `calibrator` / `reweight_spec` / `model` / `report` / `cohort_spec`。
- 审计落盘 recipe 元数据（模型权重不强制序列化；可用 recipe 确定性重训复现）。

### v8-FR-4 接受 / 回滚

- 每轮执行后计算 `Δks_val = ks_val_after - ks_val_best`。
- 接受条件：`guardrails_ok == True` 且 `Δks_val > ACCEPT_DELTA`（默认 0.002，可配置）。
- 不满足：回滚到 best 快照，`rollback_count += 1`，本轮 `accepted=False`。
- 回滚必须恢复**完整** recipe，禁止只回滚指标不回滚模型/特征。

### v8-FR-5 Patience 早停

- 连续 `PATIENCE`（默认 5）轮没有产生新 best，主循环停止。
- 结果枚举新增 `PATIENCE_STOPPED`；不改变旧枚举值。
- 新 best 时 `rounds_since_best=0`，否则 +1；写入 State 与审计。

### v8-FR-6 信用分配日志

- 每轮记录：`round`、`action`（canonical）、`mode`、`params`（精简）、`ks_val_before/after`、`delta_ks_val`、`accepted`、`rolled_back`、`guardrails_ok`、`target_met`、`model_used`、`eval_set`（固定 `val`）。
- 日志注入编排器 prompt（最近 N 条摘要）。
- 抑制规则：同一 `(action, mode, 归一化 params)` 在最近窗口内重复负贡献 ≥ `CREDIT_NEG_WINDOW` 次，则禁止/降权该动作；被抑制候选需重新生成或走确定性兜底。

### v8-FR-7 空转动作抑制

- 对 `(Adapt, mode)` 与 `(TrainStrategist, strategy)` 统计连续 `|Δks_val| ≤ ACCEPT_DELTA` 或负贡献次数。
- 连续 `STALL_PATIENCE`（默认 2）次无提升则标记 stalled；后续计划若命中 stalled 动作，编排器跳过并要求换动作。
- 被跳过事件写入信用日志（`suppressed=True`、`suppress_reason`）。

### v8-FR-8 指标口径

- 保留 `ks_oot` 作为最终 test 口径；新增 `ks_val`。
- 最终报告同时给出：`KS_train`、`KS_val`、`KS_test`、`AUC_val`、`AUC_test`、`KS_test_calibrated`、`bad_rate_train/val/test`。
- 报告必须说明：KS 对 prevalence 敏感；校准后 KS 对单调校准不敏感，主要反映 prior correction/阈值重设。
- 选择路径不得读取 `ks_test`；审计中 `selection_eval_set` 必须为 `val`。

### v8-FR-9 兼容与回退

- 旧枚举成员保留；`_coerce_agent` 旧字符串可用；旧轨迹 JSON 可加载。
- `MetricReport` 新字段有默认值；旧报告反序列化不炸。
- `LEGACY_ACTIONS=1` / `--legacy-actions`：prompt 枚举与执行路径回到旧六专家语义（仍建议仅用于回放）。
- `V8_ENABLED=0`：关闭 OOT 切分/接受回滚/patience/信用抑制，恢复 v7 行为。
- 生产配置 `/root/.env` 不改；仅通过环境变量或 CLI 控制。

---

## 6. 非功能需求

| 编号 | 要求 |
|---|---|
| NFR-V8-1 | 所有新增指标/日志可 JSON 序列化，审计脱敏逻辑不变 |
| NFR-V8-2 | 默认路径不得读取 test 参与选择；可用单测证明 |
| NFR-V8-3 | 确定性优先：reweight/calibrate 纯函数可单测；LLM 只做语义选择 |
| NFR-V8-4 | 兼容旧轨迹/旧测试；新增字段默认值不破坏反序列化 |
| NFR-V8-5 | 失败可降级：test 不可用、calibrator 拟合失败、density ratio 失败均回退 no-op 并记录 flag |
| NFR-V8-6 | 成本可控：v8 smoke 的 LLM 调用不超过现有同 tmax 水平；默认 `best_of_n=1` |

---

## 7. 验收标准（可执行）

> 基线：当前 `python3 -m pytest tests/ -q` 为 **82 passed**。新增测试目标 **≥20 个**（建议 24）。

### AC-V8-1 回归

- 运行 `python3 -m pytest tests/ -q`：**82 + N 全绿**，无 error；允许 warning。
- `python3 -m compileall src experiments config` 通过。

### AC-V8-2 专家收敛

- `AgentType` 含 `FEATURE_SELECT` / `TRAIN_STRATEGIST` / `ADAPT` / `TERMINATE`，且旧成员仍存在。
- 以 `Adapt(mode=cohort)` 执行时，行为与原 DataSelect 等价（最小样本护栏仍生效）。
- `FeatureSelect` 在 LLM 前执行确定性 PSI/IV 预筛；预筛删除数与 `removed_features` 可审计。
- 正常 v8 prompt 的 `ACTION_ENUM` 仅含 4 个 canonical 动作；`LEGACY_ACTIONS=1` 时含旧六专家 + Terminate。
- `ModelEval` / `Explanation` 不再出现在 canonical prompt，但旧计划可被内部执行/降级。

### AC-V8-3 选择不读 test

- 单测注入“读取 test 即抛异常/返回 NaN”的探针：完整跑一轮决策不触发；仅在 finalize 触发一次。
- 审计 `credit` 每条 `eval_set == "val"`；最终 `test_eval` 记录恰好 1 条。

### AC-V8-4 validation/test 切分

- 合成带 `issue_d` 的帧：validation 的全部 `issue_d` ≤ test 的最小 `issue_d`；两集合无交集；比例接近 `OOT_VAL_FRAC`。
- 样本不足时 `test_available=False`，不抛异常，报告标注。

### AC-V8-5 接受/回滚

- 构造 Δks_val > accept_delta：`accepted=True`，best 更新。
- 构造 Δks_val ≤ accept_delta：`accepted=False`，回滚后 `feature_cols/strategy/cohort_spec/report` 与快照一致，`rollback_count` +1。

### AC-V8-6 patience

- 连续 K 轮无新 best：`traj.result == PATIENCE_STOPPED`，且轮数 < tmax。
- 中途出现新 best 时计数归零。

### AC-V8-7 信用分配与空转

- 每轮审计含完整 credit 字段；编排器 prompt 文本包含最近 credit 摘要。
- 同一动作连续负贡献达到阈值后，该动作被抑制/换动作；审计含 `suppressed` 与原因。
- `Adapt` 各 mode 与 TrainStrategist 的 stalled 判定可单测。

### AC-V8-8 指标口径

- 最终报告含 `KS_train/KS_val/KS_test/AUC_val/AUC_test/KS_test_calibrated/bad_rate_*`。
- Markdown 报告含 prevalence 风险说明。
- `ks_oot` 最终等于 test 口径；运行期 legacy 别名不得被误认为 test。

### AC-V8-9 旧别名与回退

- `_coerce_agent("DataSelect")` 仍返回旧枚举；执行时 canonical 化为 Adapt(cohort) 并打弃用日志。
- 旧轨迹 JSON（含 `DataSelect/FeatureFilter/ModelEval/Explanation`）可 `load_trajectory` 且不炸。
- `V8_ENABLED=0` 下 OOT 不分 test、不做 accept/rollback/patience，旧行为可复现。
- `--legacy-actions` 下旧动作可执行。

### AC-V8-10 smoke

- `python3 -m experiments.run_refresh --scenario mild_stable_0 --subset 2000 --tmax 3 --best-of-n 1` 能结束（真实 LLM 或假客户端），结果为枚举值之一。
- `logs/<scenario>/round_*.json` 含 `credit`；存在一次最终 test 评估记录；无密钥泄露。

---

## 8. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| OOT 前段 validation 样本过少，噪声大 | 接受/回滚误判 | 设最小样本阈值；不足则 `test_available=False` 并降级；`accept_delta` 可调 |
| KS 对 prevalence 敏感，跨期不可比 | 误读“提升” | 强制同时报 AUC/校准后 KS/prevalence；报告写明不可比风险 |
| 单调校准不改变 KS | “校准后 KS”看似无变化 | 明确校准后 KS 主要体现 prior correction/阈值重设；不将单调校准当作提升来源 |
| 回滚不彻底（只回指标） | 状态漂移、审计不自洽 | 快照覆盖 recipe 全字段 + model；单测断言对象/字段一致 |
| 信用抑制误杀有效动作 | 过早放弃 | 用“近期重复负贡献”而非单次负；可配置窗口；保留换动作而非直接终止 |
| 兼容层复杂 | 旧测试/旧轨迹炸 | 新字段全部默认值；旧枚举保留；`V8_ENABLED=0` 总回退；新增兼容单测 |
| density ratio 估计不稳 | 权重极端、训练不稳 | clip 权重；失败回退 no-op 并记录 flag |
| 本轮只做 smoke | 真实收益未证 | 明确“工程验收优先”；长实验留 v9；报告中不宣称收益 |

---

## 9. 依赖与假设

- 现有 LightGBM / numpy / pandas / sklearn 环境可用（isotonic/platt 优先用 sklearn，缺失则纯 numpy 回退）。
- `issue_d` 在 frame 中存在且可解析；OOT 窗口内时间有序。
- LLM 客户端可用（真实或假客户端）；无 key 时 smoke 使用 fake client。
- 不引入新数据库/外部服务；不修改 `/root/.env`。

---

## 10. 里程碑

| 里程碑 | 内容 | 退出条件 |
|---|---|---|
| M-v8-0 | 文档定稿（PRD/TRD/规划更新） | 本文评审通过 |
| M-v8-1 | types/prompts/兼容层 | 旧测试全绿；新枚举/别名单测通过 |
| M-v8-2 | OOT split + validation 指标 + 不读 test | 切分/选择路径单测通过 |
| M-v8-3 | FeatureSelect 预筛 + Adapt(cohort/reweight/calibrate) | 确定性单测 + smoke 通过 |
| M-v8-4 | recipe/accept/rollback/patience/credit/stall | 控制器单测 + smoke 日志验收 |
| M-v8-5 | 报告与实验脚本收口 | AC-V8 全绿；文档回填 smoke 结果 |

---

## 11. 待确认问题（评审用）

1. OOT validation/test 默认按时间 **50/50** 切分是否接受？是否改为 60/40 以给 validation 更多决策样本？
2. `ACCEPT_DELTA` 默认 **0.002** 是否合适？是否需要本轮就引入 bootstrap/1SE 作为接受门槛（会增加运行时间）？
3. “校准后 KS”是否接受作为**附加指标**（承认单调校准不改变 KS，仅 prior correction/阈值重设可能改变），而不作为主验收门槛？
