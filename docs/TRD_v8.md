# ACRM v8 · 技术设计文档（TRD_v8）

| 项 | 内容 |
|---|---|
| 文档名 | ACRM v8 技术设计文档 |
| 版本 | v8.0（Draft for Review） |
| 上游 | `docs/PRD_v8.md`、`docs/优化规划.md` |
| 范围 | P0（OOT validation/test、诚实指标）+ P2（recipe/accept/rollback/patience/credit/stall）+ 专家收敛 |
| 明确不做 | BO/bandit、独立 hypothesis agent、分段/ensemble、完整 adapt_train、80 轮长跑、改 `/root/.env`、git 提交 |
| 兼容目标 | 82 现有测试全绿；旧轨迹/旧报告可读；`--legacy-actions` 与 `V8_ENABLED=0` 可回退 |

---

## 1. 设计原则

1. **选择只看 validation**：任何用于“选谁 / 留不留 / 早不早停”的指标，必须来自 validation；test 在代码路径上物理隔离，只在 finalize 调用一次。
2. **收敛优先于堆叠**：不新增独立 agent；旧专家能力通过“吸收 / 内化 / 别名”进入 3 专家 + Terminate。
3. **确定性能力下沉**：PSI/IV 预筛、reweight、calibrate 均为纯函数/确定性类，LLM 只做语义选择；避免随机性污染评估与审计。
4. **快照-回滚原子化**：一次接受/回滚覆盖 recipe 全字段 + model + report，禁止部分回滚。
5. **审计即事实**：每轮 credit 记录与最终 test 记录都是结构化 JSON；报告数值可从审计重放。
6. **默认可退**：所有 v8 行为有开关；任何新模块导入失败/数据不足都降级不崩溃。

---

## 2. 总体架构与数据流

### 2.1 组件视图

```
                    ┌──────────────────────────────────────────┐
                    │              Orchestrator                │
                    │  produce_plan / delegate / accept / stop │
                    └───────┬───────────────┬──────────────────┘
                            │               │
             ┌──────────────▼───┐   ┌───────▼──────────────┐
             │ 3 Specialists    │   │ Internal Capabilities │
             │ FeatureSelect    │   │ _refit_and_eval       │
             │ TrainStrategist  │   │ compute_metrics       │
             │ Adapt(mode=...)  │   │ _finalize_test_eval   │
             └────────┬─────────┘   │ credit log / snapshot │
                      │             └───────┬──────────────┘
        ┌─────────────▼──────────┐  ┌───────▼───────────────┐
        │ data / models / metrics│  │ knowledge(rules,      │
        │ reweight, calibration  │  │ retrieval, alignment) │
        └────────────────────────┘  └───────────────────────┘
```

### 2.2 主数据流（单轮）

```
frame
 └─ train_window ──► train_df ──► (可选) valid_df  # LightGBM 早停内层
 └─ oot_window   ──► oot_df
                      └─ 时间切分 ──► val_df（决策） + test_df（封存）
                                          │
round t:
  s_{t-1} ──► produce_plan(credit_text) ──► Plan
        ──► canonicalize(legacy) / stall_strip ──► Action
        ──► delegate(Action) ──► context 更新（train_df/feature_cols/strategy/...）
        ──► _refit_and_eval()  # 只用 train_df + val_df
        ──► credit_entry(delta_ks_val)
        ──► accept? 是: snapshot=best ; 否: restore(best_snapshot)
        ──► update_state(s_t, accepted, rollback_count, rounds_since_best)
        ──► termination check (CONVERGED / PATIENCE / TMAX / TERMINATE)
finalize:
  ──► _finalize_test_eval()  # 唯一一次 test 打分
  ──► 报告 + 审计 + 轨迹落盘
```

### 2.3 关键不变量

- `INV-1`：`test_df` 在 `run()` 正常轮次中**只作为封存数据存在**，不得传入任何选择函数。
- `INV-2`：`self.best_snapshot` 中的 `report` 永远是 validation 口径。
- `INV-3`：一次 run 中 `_finalize_test_eval()` 最多执行一次（`self.test_eval_done` 幂等）。
- `INV-4`：回滚后 `context` 的 recipe 字段与快照逐字段相等（DataFrame 允许引用相等，内容不得被就地修改）。
- `INV-5`：每条 credit 的 `eval_set == "val"`；`ks_test` 字段在轮次中为 `None`。

---

## 3. 专家收敛映射（旧 → 新）

| 旧动作 | v8 归属 | 形态 | 行为 | 兼容策略 |
|---|---|---|---|---|
| `DataSelect` | `Adapt(mode=cohort)` | LLM + 确定性护栏 | 生成 cohort DSL（obs/perf/filter），`cohort.interpret` 执行；最小样本/空集回退 | 旧名保留；canonical 化映射；旧类 `DataSelectAgent` 保留并打 deprecation |
| `FeatureFilter` | `FeatureSelect(mode=prefilter)` | 确定性 | PSI/IV 预筛在 FeatureSelect 内先跑；产出 `prefilter_removed` | 旧名映射为“仅预筛、不调 LLM”；`FeatureFilterAgent`/`filter_features` 保留 |
| `FeatureSelect` | `FeatureSelect` | LLM + 确定性兜底 | 在预筛后的池上做增量 drop/add；`ensure_min_features`；|deterministic_shortlist| 兜底 | 原类保留，execute 增加预筛阶段 |
| `TrainStrategist` | `TrainStrategist` | LLM | 语义策略 → solver 映射 → 训练 | 不变 |
| `ModelEval` | 内部 `_refit_and_eval` / `compute_metrics` | 确定性 | 每轮仅评估 validation；不产生独立动作 | 旧名作为 legacy action 可执行（内部评估），canonical prompt 不含 |
| `Explanation` | 内部最终报告/审计叙述 | 确定性模板（SHAP 可选） | finalize 生成自然语言摘要；不改变模型 | 旧名 legacy 可执行（no-op/叙述），canonical prompt 不含 |
| —（新增） | `Adapt(mode=reweight)` | 确定性 | 时间衰减 / 密度比 importance weighting | 默认开启可选；失败回退 no-op |
| —（新增） | `Adapt(mode=calibrate)` | 确定性 | prior correction / isotonic / Platt / 阈值重设 | 默认可选；失败回退 no-op |
| —（新增） | `Adapt(mode=adapt_train)` | 桩 | 近期窗口/加权/增量 fine-tune 接口 | 默认关闭；返回 stub flag，不改变状态 |

**canonical 执行集合（默认）**：`FeatureSelect`、`TrainStrategist`、`Adapt`、`Terminate`。
**legacy 执行集合（`LEGACY_ACTIONS=1`）**：六专家 + `Terminate`，行为与 v7 一致。

---

## 4. 核心数据结构改动（`src/acrm/types.py`）

### 4.1 枚举

```python
class AgentType(str, enum.Enum):
    FEATURE_SELECT = "FeatureSelect"
    TRAIN_STRATEGIST = "TrainStrategist"
    ADAPT = "Adapt"
    TERMINATE = "Terminate"
    UNKNOWN = "Unknown"
    # ---- deprecated aliases（保留可解析/可反序列化）----
    DATA_SELECT = "DataSelect"
    FEATURE_FILTER = "FeatureFilter"
    MODEL_EVAL = "ModelEval"
    EXPLANATION = "Explanation"
```

```python
class TrajectoryResult(str, enum.Enum):
    CONVERGED = "CONVERGED"
    TERMINATED = "TERMINATED"
    HUMAN_HANDOVER = "HUMAN_HANDOVER"
    TMAX_EXCEEDED = "TMAX_EXCEEDED"
    PATIENCE_STOPPED = "PATIENCE_STOPPED"   # v8 新增
```

### 4.2 新增 dataclass

```python
@dataclass
class AdaptSpec:
    mode: str = "cohort"          # cohort|reweight|calibrate|adapt_train
    params: dict = field(default_factory=dict)

@dataclass
class CalibrationSpec:
    method: str = "none"          # none|prior|isotonic|platt
    target_prevalence: Optional[float] = None
    threshold: Optional[float] = None

@dataclass
class ReweightSpec:
    method: str = "none"          # none|time_decay|density_ratio
    half_life_days: int = 180
    clip: float = 10.0

@dataclass
class Recipe:
    recipe_id: str = ""
    round: int = 0
    cohort_spec: dict = field(default_factory=dict)
    reweight: ReweightSpec = field(default_factory=ReweightSpec)
    feature_cols: list = field(default_factory=list)
    strategy: str = "base"
    calibration: CalibrationSpec = field(default_factory=CalibrationSpec)
    prefilter: dict = field(default_factory=dict)

@dataclass
class CreditEntry:
    round: int = 0
    action: str = ""
    mode: str = ""
    params: dict = field(default_factory=dict)
    ks_val_before: float = 0.0
    ks_val_after: float = 0.0
    delta_ks_val: float = 0.0
    accepted: bool = False
    rolled_back: bool = False
    guardrails_ok: bool = True
    target_met: bool = False
    model_used: str = ""
    eval_set: str = "val"
    suppressed: bool = False
    suppress_reason: str = ""
```

### 4.3 `State` 扩展（全部有默认值，旧反序列化不炸）

```python
ks_val: Optional[float] = None
ks_test: Optional[float] = None
recipe_id: str = ""
accepted: Optional[bool] = None
rollback_count: int = 0
rounds_since_best: int = 0
```

### 4.4 `MetricReport` 扩展（全部有默认值）

```python
ks_val: Optional[float] = None
ks_test: Optional[float] = None
auc_val: Optional[float] = None
auc_test: Optional[float] = None
psi_val: Optional[float] = None
psi_test: Optional[float] = None
ks_test_calibrated: Optional[float] = None
bad_rate_train: Optional[float] = None
bad_rate_val: Optional[float] = None
bad_rate_test: Optional[float] = None
eval_set: str = "val"          # val|test；仅观测，不参与选择
```

- `ks_oot` 语义：**运行期**为 OOT 决策集（validation）的 legacy 别名；**finalize 后**覆盖为 test 值（= `ks_test`）。报告必须优先读 `ks_val`/`ks_test`，不得用 `ks_oot` 推断 test。
- `metric_report_from_dict` 对缺字段使用 `None`，保证旧 JSON 可读。

### 4.5 序列化

新增 `recipe_to_dict` / `recipe_from_dict` / `credit_entry_to_dict`；`to_jsonable` 已可处理 dataclass/enum，无需改主逻辑。

---

## 5. 主循环状态机

### 5.1 状态定义

| 状态 | 进入条件 | 动作 | 退出 |
|---|---|---|---|
| `S0_INIT` | `run()` 开始 | `load_context()`：切 train/OOT、OOT→val/test、基线训练、s0 | → `S1_PLAN` |
| `S1_PLAN` | 每轮开始 | 组装 prompt（含 credit）→ `_produce_plan` | 合规 `Plan` → `S2_EXEC`；Terminate → `S5_TERM` |
| `S2_EXEC` | 有计划 | canonical 化 / stall 抑制 → `delegate` | `Outcome` → `S3_EVAL` |
| `S3_EVAL` | 动作完成 | `_refit_and_eval`（仅 val）→ 生成 `CreditEntry` | → `S4_ACCEPT` |
| `S4_ACCEPT` | 有 Δks_val | `Δ > accept_delta 且 guardrails_ok` → 接受 + snapshot；否则回滚 | → `S6_STOP_CHECK` |
| `S5_TERM` | LLM Terminate | guardrails ∧ target_met ? `TERMINATED` : `HUMAN_HANDOVER` | → `S7_FINAL` |
| `S6_STOP_CHECK` | 状态已更新 | 双达标→`CONVERGED`；patience 用尽→`PATIENCE_STOPPED`；tmax→`TMAX_EXCEEDED` | → `S1_PLAN` / `S7_FINAL` |
| `S7_FINAL` | 任一终止 | `_finalize_test_eval()`（一次）→ 报告/审计/记忆落盘 | 返回 traj |

### 5.2 判定优先级（必须按序）

1. `guardrails_ok(s_t) and target_met(s_t)` → `CONVERGED`（目标与护栏都用 validation）。
2. `rounds_since_best >= PATIENCE` → `PATIENCE_STOPPED`。
3. `t >= tmax` → `TMAX_EXCEEDED`（若从未训练出模型 → `HUMAN_HANDOVER`）。
4. LLM `Terminate`：若双达标 → `TERMINATED`，否则 `HUMAN_HANDOVER`（保持论文语义）。
5. `V8_ENABLED=0`：跳过 2，恢复 v7 的 1/3/4 顺序。

### 5.3 接受/回滚状态转移

```
best(ks_val=B)
   │ 执行动作
   ▼
candidate(ks_val=C)
   ├─ C - B > δ 且 guardrails_ok ──► accepted=True，B←C，snapshot←candidate，streak=0
   └─ 否则 ────────────────────────► accepted=False，restore(snapshot)，rollback_count+=1，streak+=1
```

- `δ = ACCEPT_DELTA`（默认 0.002）。
- `guardrails_ok` 基于 validation 的 PSI/样本量，不使用 test。
- 回滚后本轮 `Outcome` 保留“尝试结果”，但 `context` 恢复 best；审计同时记录尝试与接受结果。

---

## 6. Recipe、快照与回滚

### 6.1 快照内容

`Orchestrator._snapshot() -> dict` 返回（浅引用即可，专家以替换方式更新）：

```
{
  "recipe": Recipe,
  "train_df": DataFrame,        # 引用
  "feature_cols": list,
  "strategy": str,
  "cohort_spec": dict,
  "reweight_spec": ReweightSpec,
  "calibration_spec": CalibrationSpec,
  "calibrator": object|None,    # 已拟合校准器
  "prefilter": dict,
  "model": LGBMModel,
  "report": MetricReport,       # validation 口径
  "round": int,
}
```

### 6.2 恢复

`_restore(snapshot)`：把上述字段写回 `self.context`，并把 `self.best_report/best_state/recipe_id` 对齐。恢复不触发重新训练（model 已在快照）。

### 6.3 保存/加载

- 落盘：`Recipe` + `CreditEntry` 写入审计 JSON；模型权重默认不落盘（体积/兼容）。
- 复现：由 `Recipe` 的 `cohort_spec/feature_cols/strategy/reweight/calibration` 确定性重训即可；报告中注明“权重未序列化，按 recipe 可重训复现”。

---

## 7. 信用分配与空转抑制

### 7.1 信用日志

- 存储：`self.credit_log: list[CreditEntry]`（内存，最多保留 `CREDIT_LOG_LIMIT`）。
- 注入：`prompts.orchestrator_user(..., credit_text=self._credit_text())`，最近 `CREDIT_PROMPT_LIMIT` 条。
- 摘要格式（示例）：

```
【近期信用分配（validation）】
r3 Adapt(reweight,time_decay) Δks_val=+0.004 accepted=True
r4 TrainStrategist(high_regularization) Δks_val=-0.006 accepted=False rolled_back=True
r5 Adapt(calibrate,prior) Δks_val=+0.000 suppressed=True reason=repeat_negative
```

### 7.2 抑制规则（确定性）

- 键：`key = (action, mode, json.dumps(normalized_params, sort_keys=True))`。
- 计数：最近 `CREDIT_NEG_WINDOW` 条中，`delta_ks_val <= 0` 且 `accepted=False` 的次数。
- 惩罚：次数 ≥ `CREDIT_NEG_THRESHOLD` → `banned`；`delta` 为负的次数多则为 `deprioritized`（prompt 提示，不硬禁）。
- 空转：对同一 action/mode 连续 `STALL_PATIENCE` 次 `|Δ| ≤ ACCEPT_DELTA` → `stalled`，计划命中则跳过。
- 处理顺序：`canonicalize → stall/banned check → 若命中追加 retry_msgs 重生成 → 超过 REPROMPT_MAX 使用确定性兜底计划`。
- 兜底计划：`TrainStrategist(strategy=base)`（若 stalled）或 `FeatureSelect(prefilter only)`；仍失败则 `Terminate` 转人工。

### 7.3 与 fusion 的边界

`knowledge/fusion.generate_then_validate` 不感知 credit；抑制在 `Orchestrator._produce_plan` 内、调用 fusion 的 `orchestrator_fn` 时完成。fusion 校验仍以 `rules.validate` 为准。

---

## 8. OOT validation/test 切分与指标口径

### 8.1 切分算法

`Orchestrator._split_oot(oot_df) -> (val_df, test_df, meta)`：

1. 若 `oot_df` 为空或 `len < 2 * OOT_MIN_SPLIT` → `val_df=oot_df, test_df=None, test_available=False`。
2. 按 `issue_d` 稳定排序（同日期用原索引稳定排序）。
3. `n_val = int(round(len * OOT_VAL_FRAC))`，clamp 到 `[OOT_MIN_SPLIT, len - OOT_MIN_SPLIT]`。
4. `val_df = sorted.iloc[:n_val]`；`test_df = sorted.iloc[n_val:]`。
5. 返回 `meta`：`{"val_window": (min,max), "test_window": (min,max), "val_frac": ..., "test_available": bool}`。

**选择原因**：OOT 是连续时间；前段更接近“触发后近期”，适合做决策验证；后段留作最终 test，模拟真正的未来；时间切分避免随机泄漏与未来信息回填。

### 8.2 评估职责

| 场景 | 函数 | 数据集 | 写入 |
|---|---|---|---|
| 每轮 refit | `_refit_and_eval` | `train_df` + `val_df` | `report.ks_val/auc_val/psi_val/bad_rate_val`；`ks_oot=ks_val`（legacy 别名） |
| best-of-N 候选 | `_score_candidate` | 克隆 context + `val_df` | 仅 validation score |
| 接受/回滚 | `_accept_or_rollback` | validation report | `CreditEntry` |
| finalize | `_finalize_test_eval` | `best_report.model` + `test_df` | `report.ks_test/auc_test/psi_test/ks_test_calibrated/bad_rate_test`；`ks_oot=ks_test` |

### 8.3 指标说明

- KS 对 prevalence 敏感：`bad_rate_train/val/test` 必须同时报告。
- 单调校准（isotonic/Platt）不改变排序 → 校准后 KS 不变；`ks_test_calibrated` 主要反映 prior correction 或阈值重设。
- 报告必须包含一行风险提示，禁止只报 KS 单指标。

---

## 9. 文件 + 类/函数级改动清单

> 约定：`I` = 输入，`O` = 输出，`F` = 失败处理。签名以最终实现为准，但语义/边界不得偏离。

### 9.1 `src/acrm/types.py`

| 改动 | 签名 / 字段 | I/O | F |
|---|---|---|---|
| 扩 `AgentType` | 新增 `ADAPT`；保留旧成员 | — | 旧名字符串仍可 `AgentType(value)` |
| 扩 `TrajectoryResult` | `PATIENCE_STOPPED` | — | 旧值不变 |
| 扩 `State` | `ks_val/ks_test/recipe_id/accepted/rollback_count/rounds_since_best` | — | 默认值保证旧反序列化 |
| 扩 `MetricReport` | 8.4 字段 | — | 默认 `None` |
| 新增 `AdaptSpec/CalibrationSpec/ReweightSpec/Recipe/CreditEntry` | dataclass | — | `recipe_from_dict` 宽容缺字段 |
| 改 `state_from_dict` | 读取新字段默认值 | dict | 缺键回退 |
| 改 `metric_report_from_dict` | 读取新字段 | dict | 缺键 `None` |
| 新增 `recipe_to_dict/recipe_from_dict/credit_entry_to_dict` | 纯函数 | dataclass | 非法输入返回默认对象 |

### 9.2 `src/acrm/orchestrator.py`

| 改动 | 签名 | I/O | F |
|---|---|---|---|
| 扩 `__init__` | 新增 `best_snapshot`, `credit_log`, `rollback_count`, `stall_counts`, `banned_keys`, `rounds_since_best`, `test_eval_done`, `test_meta` | — | 读取 settings 失败用默认 |
| `load_context` | 拆分 OOT；构造 s0 含 `ks_val` | frame/windows → State | OOT 太小时 `test_available=False`，不崩 |
| 新增 `_split_oot` | `(oot_df) -> (val_df, test_df, meta)` | DataFrame → tuple | 空/不足回退全量 val |
| 改 `_refit_and_eval` | 仅 val 评估；更新 `ks_val`；`ks_oot=ks_val` | context → None | 空/单类 → `refit_skipped=True` |
| 新增 `_finalize_test_eval` | `() -> MetricReport|None`；幂等 | — | 无 test/model → `None` + flag |
| 新增 `_decision_ks` | `(report_or_state) -> float` | report/state → float | 优先 `ks_val`，无则 `ks_oot` |
| 新增 `_snapshot` | `() -> dict` | — | 字段缺失用当前 context |
| 新增 `_restore` | `(snap: dict) -> None` | dict | 快照损坏则保留当前并告警 |
| 新增 `_accept_or_rollback` | `(state, outcome, entry) -> bool` | — | 异常 → 回滚 + flag |
| 新增 `_record_credit` | `(entry) -> None` | — | 超限裁剪 |
| 新增 `_credit_text` | `(limit) -> str` | — | 空返回 "" |
| 新增 `_canonicalize_plan` | `(plan) -> Plan` | Plan → Plan | 旧名映射 Adapt/内部；未知保留 UNKNOWN |
| 新增 `_normalize_params` | `(action, mode, config) -> dict` | — | 仅保留白名单键 |
| 新增 `_apply_stall_suppression` | `(plan) -> (Plan, str|None)` | — | 命中返回原因，不抛 |
| 新增 `_mark_stall` | `(action, mode, delta) -> None` | — | 计数裁剪 |
| 改 `_produce_plan` | 注入 credit；抑制命中重提示；兜底计划 | state → Plan | 重试耗尽 → 兜底/Terminate |
| 改 `_generate_plan` | 传 `credit_text`；legacy 枚举 | state/msgs → (Plan, score) | 解析失败保持原异常语义 |
| 改 `parse_action` | canonical 化；mode 写入 config | Plan → Action | 未知 action 抛错（保留 BUG-8） |
| 改 `_agent_for` | `ADAPT→AdaptAgent`；旧名保留映射 | AgentType → Specialist | 无类 → ValueError |
| 改 `delegate` | `MODEL_EVAL` 走内部；`EXPLANATION` 叙述；`ADAPT` 分派 | Action → Outcome | 专家异常 → Outcome 失败 + flag |
| 改 `_prepare_typed_inputs` | 按 Adapt mode 装配；FeatureSelect 预筛 + SHAP | Action → None | 缺数据跳过 |
| 改 `_drift_signal` | 加 `ks_val/target_ks` | State → dict | 缺字段默认 |
| 改 `check_guardrails` | 用 val 的 psi/样本 | State → bool | report 缺失回退 state |
| 改 `target_met` | 用 `_decision_ks` | State → bool | 无 val 回退 ks_oot |
| 改 `update_state` | 写 `ks_val/ks_test/accepted/rollback_count/rounds_since_best` | State, Outcome → State | 缺 report 沿用 prev |
| 改 `_record_best` | validation 评分 + tie-break `recipe_id` | report, State → None | report/score None 跳过 |
| 改 `_score_candidate` | 克隆上只评估 val；`ks_oot=ks_val` | Plan, State → float|None | 违规/无 report → None |
| 改 `run` | 插入 credit/accept/patience/finalize_test；legacy 分支 | — → Trajectory | 异常 → 转人工/落盘 |
| 改 `_finalize` | 先 `_finalize_test_eval` 再落盘 | — | test 失败不阻断落盘 |
| 改 `_coerce_agent` | 新 `adapt` 字符串 + 旧别名 | str → AgentType | 未知 → UNKNOWN |
| 新增 `_canonical_action` / `_canonical_mode` | 纯函数 | — | 非法 mode 回退 cohort |

**`run()` 伪流程（关键顺序）**：

```
state = load_context()
warmup_memory()
for t in 1..tmax:
    context["state"] = state
    plan = _produce_plan(state)                 # credit + suppress + legacy
    if plan.action == TERMINATE: ... break
    a = parse_action(plan)
    o = delegate(a)
    if a.agent in (FEATURE_SELECT, ADAPT, legacy DATA_SELECT/FEATURE_FILTER):
        _refit_and_eval()
    entry = _make_credit(state, a, o)
    accepted = _accept_or_rollback(state, o, entry)
    _record_credit(entry)
    audit.persist_round(..., extra={"credit": entry, "recipe": recipe})
    s = update_state(state, o, accepted)
    if converged: CONVERGED; break
    if patience_exceeded: PATIENCE_STOPPED; break
    state = s
else: TMAX_EXCEEDED
_finalize_test_eval()   # 仅此处读 test
_finalize()
```

### 9.3 `src/acrm/llm/prompts.py`

| 改动 | 签名 | I/O | F |
|---|---|---|---|
| 改 `ACTION_ENUM` | canonical 4 项 | — | 旧 `LEGACY_ACTION_ENUM` 保留 |
| 新增 `LEGACY_ACTION_ENUM` | 旧六专家 + Terminate | — | — |
| 新增 `action_enum(legacy=False)` | `-> list[str]` | — | 非法参数回退 canonical |
| 改 `orchestrator_system` | `(cfg, include_preference=True, include_credit=True, legacy_actions=False)` | — | 缺 cfg 用默认 |
| 改 `orchestrator_user` | `(..., credit_text="", legacy_actions=False)` | — | 空 credit 不追加块 |
| 新增 `_credit_block(entries)` | `-> str` | — | 空返回 "" |
| 新增 `adapt_system(mode)` | 按 mode 返回 schema | — | 未知 mode 回退 cohort |
| 新增 `adapt_user(state, mode, typed)` | 按 mode 渲染 | — | 缺 typed 用默认 |
| `data_select_system/user` | 标记 deprecated，内部转 `adapt_*(cohort)` | — | 保持签名 |
| 改 `feature_select_system` | 说明“输入已经过确定性预筛” | — | — |
| 改 `train_strategist_user` | 可选 `credit_text` | — | 空不追加 |

### 9.4 `src/acrm/agents/`

| 文件/类 | 改动 | I/O | F |
|---|---|---|---|
| `adapt.py` 新增 `AdaptAgent` | `execute(context) -> Outcome`；`context["config"]["mode"]` 或 `context["adapt_mode"]` | context → Outcome | 未知 mode → no-op + flag；异常 → no-op + flag |
| 同上 `_run_cohort` | 复用 `parse_cohort_spec/cohort.interpret` | context → Outcome | 空/小样本回退原 train_df |
| 同上 `_run_reweight` | 调用 `data.reweight`；写 `reweight_spec`/`sample_weight` | context → Outcome | 估计失败 → no-op |
| 同上 `_run_calibrate` | 调用 `models.calibration`；写 `calibrator/calibration_spec` | context → Outcome | 拟合失败 → no-op |
| 同上 `_run_adapt_train` | 桩：返回 `diagnostic_flags={"adapt_train_stub": True}` | context → Outcome | 永不改状态 |
| `feature_select.py` | `execute` 前置 `prefilter_features`；`delta` 合并 `prefilter_removed` | context → Outcome | 预筛空 → 保留当前；LLM 失败 → 确定性短名单 |
| `feature_select.py` 新增 `prefilter_features` | `(features, train_df, oot_df, cfg) -> (kept, removed)` | — | 缺列标 MISSING |
| `feature_filter.py` | `FeatureFilterAgent` 标 deprecated；`filter_features` 不变 | — | 旧测试继续可用 |
| `data_select.py` | 标 deprecated；逻辑保留，供 Adapt(cohort) 复用 | — | 旧测试继续可用 |
| `model_eval.py` | 新增 `compute_eval_report(model, train_df, eval_df, feature_cols, eval_name="val")`; `compute_metrics` 保留 | — | 空 eval → 返回默认/抛由上层处理 |
| `model_eval.py` `ModelEvalAgent` | 标 deprecated；执行内部评估（val） | — | 同上 |
| `explanation.py` | 标 deprecated；新增确定性 `summarize(report)` 供 finalize | — | report 缺失给默认文案 |
| `agents/__init__.py` | 导出 `AdaptAgent`；旧导出保留；新增 `CANONICAL_AGENTS` | — | 导入失败不影响旧名 |

### 9.5 新增确定性模块

| 文件 | 函数/类 | I/O | F |
|---|---|---|---|
| `src/acrm/data/reweight.py`（新） | `time_decay_weights(dates, half_life_days) -> np.ndarray` | dates → weights | 全 NaT/空 → 全 1 |
| 同上 | `density_ratio_weights(train_X, ref_X, clip=10.0) -> np.ndarray` | arrays → weights | 估计失败 → 全 1 |
| 同上 | `normalize_weights(w) -> np.ndarray` | — | 和为 0 → 全 1 |
| 同上 | `Reweighter`（可选类） | fit/transform | 异常回退恒等 |
| `src/acrm/models/calibration.py`（新） | `PriorCorrector.fit(scores, y)` / `transform(scores)` | — | 单类 → 恒等 |
| 同上 | `fit_isotonic(scores, y)` / `fit_platt(scores, y)` | — | 样本不足/单类 → 恒等 + flag |
| 同上 | `apply_calibrator(calibrator, scores)` | — | calibrator None → 原分数 |
| 同上 | `reset_threshold(scores, target_rate)` | — | 非法 rate → 原阈值 |
| `src/acrm/metrics/report.py` | `build_dual_report(train_scores, train_y, val_scores, val_y, test_scores=None, test_y=None, ...)` | — | test 缺省 → `test=None` |
| `src/acrm/metrics/ks.py` | `calibrated_ks(scores, y, calibrator=None)` | — | calibrator None → 普通 KS |

### 9.6 `src/acrm/models/lgbm.py` / `solver.py`

| 改动 | 签名 | I/O | F |
|---|---|---|---|
| `lgbm.train` | 增可选 `sample_weight=None`, `eval_sample_weight=None` | df → (model, info) | 权重长度不符 → 忽略并告警 |
| `lgbm.predict` | 不变 | — | — |
| `solver` | 增 `weight_mode` 透传（可选） | strategy → params | 未知 → base |

### 9.7 `src/acrm/knowledge/rules.py`

| 改动 | 签名 | I/O | F |
|---|---|---|---|
| 改 `validate` | 支持 `Adapt`：cohort→OBS_WINDOW/LEAKAGE；reweight/calibrate→白名单 + 禁泄露；adapt_train→窗口 | plan/ctx → violations | 未知 mode 不做额外放行 |
| 新增 `_adapt_config(plan)` | 归一化 config | — | 非法回空 |
| `validate_state` | 不变（仍用于终止） | — | — |

### 9.8 `config/settings.py`

新增 env 配置（见 §10），全部有默认值；不改 `/root/.env`。

### 9.9 `experiments/`

| 文件 | 改动 | I/O | F |
|---|---|---|---|
| `_common.py` | `build_scenario` 透传 v8 开关；`run_orchestrator` 汇总 `ks_val/ks_test/auc_*/credit/rollback_count/patience`；`run_hpo_only` 改为 val 选策略、test 只评一次 | — | 旧字段保留 |
| `run_refresh.py` | 打印 `KS_val/KS_test/AUC/校准后 KS/prevalence`；新增 `--legacy-actions`、`--compat-v7` | — | 缺 test 显式提示 |
| `run_ablation.py` | 新增可选档 `reweight_only`/`calibrate_only`（确定性静态基线）；保证选择只 val | — | 失败回退旧四档 |
| `report.py` | 表格加 val/test/AUC/校准 KS/prevalence + credit/rollback/patience 摘要 | — | 缺字段显示 — |
| `run_suite.py` | 新增 `v8_smoke` step（小 tmax）；传开关 | — | 断点/重试机制复用 |

### 9.10 审计

| 文件 | 改动 | I/O | F |
|---|---|---|---|
| `audit.py` | `persist_round` 支持 `extra={"credit": ..., "recipe": ..., "test_eval": ...}` | — | 脱敏不变；序列化失败降级 `str` |
| 新增（可选） | `logs/<sid>/credit.jsonl` 追加写 | — | 失败不影响主流程 |

---

## 10. 配置项

| 配置 | 默认 | 说明 |
|---|---|---|
| `V8_ENABLED` | `1` | 总开关；0 = v7 行为（不切 test、不 accept/rollback/patience/credit 抑制） |
| `OOT_VAL_FRAC` | `0.5` | OOT 前段 validation 比例 |
| `OOT_MIN_SPLIT` | `200` | 切分最小样本/段；不足则 `test_available=False` |
| `ACCEPT_DELTA` | `0.002` | 接受阈值：`Δks_val > ACCEPT_DELTA` |
| `PATIENCE` | `5` | 连续无新 best 早停轮数 |
| `STALL_PATIENCE` | `2` | 同一动作连续空转阈值 |
| `CREDIT_LOG_LIMIT` | `200` | 内存信用日志上限 |
| `CREDIT_PROMPT_LIMIT` | `8` | 注入 prompt 的最近条数 |
| `CREDIT_NEG_WINDOW` | `5` | 统计重复负贡献的窗口 |
| `CREDIT_NEG_THRESHOLD` | `2` | 窗口内负贡献达到该值则禁止 |
| `LEGACY_ACTIONS` | `0` | 1 = prompt/执行保留旧六专家语义 |
| `FEATURE_PREFILTER` | `1` | FeatureSelect 是否先做确定性 PSI/IV 预筛 |
| `REWEIGHT_MODE` | `none` | `none|time_decay|density_ratio`（Adapt 默认动作） |
| `REWEIGHT_HALF_LIFE_DAYS` | `180` | 时间衰减半衰期 |
| `REWEIGHT_CLIP` | `10.0` | 权重截断 |
| `CALIBRATE_MODE` | `none` | `none|prior|isotonic|platt` |
| `CALIBRATE_TARGET_PREVALENCE` | `None` | prior correction 目标坏账率 |
| `ADAPT_TRAIN_ENABLED` | `0` | adapt_train 是否允许（默认桩） |
| `TEST_EVAL_ONCE` | `1` | 强制 test 只评一次（幂等） |
| `CALIBRATION_MIN_SAMPLES` | `200` | 校准最小样本，不足回退恒等 |

优先级：CLI（实验脚本）> 环境变量 > `settings.py` 默认。生产 `/root/.env` 不修改。

---

## 11. 兼容与迁移

### 11.1 枚举/字符串

- `AgentType` 保留旧成员；`AgentType("DataSelect")` 仍成功。
- `_coerce_agent` 增加 `"adapt"`/`"adapt_*"`；旧字符串映射不变。
- `memory/trajectory._coerce_agent` 依赖 `AgentType(value)`，旧轨迹可读。

### 11.2 canonical 化矩阵

| 输入 action | `V8_ENABLED=1` 且非 legacy | `LEGACY_ACTIONS=1` 或 `V8_ENABLED=0` |
|---|---|---|
| `DataSelect` | `Adapt(mode=cohort)` | `DataSelect` 原路径 |
| `FeatureFilter` | `FeatureSelect(mode=prefilter)`（不调 LLM） | `FeatureFilter` 原路径 |
| `FeatureSelect` | `FeatureSelect` | 同 |
| `TrainStrategist` | 同 | 同 |
| `ModelEval` | 内部 `_refit_and_eval`（不产生独立步） | 内部评估（legacy 动作） |
| `Explanation` | 内部 finalize 叙述 | `ExplanationAgent` 叙述 |
| `Adapt` | 按 mode 执行 | 同样支持（新动作在 legacy 下也可用） |

### 11.3 数据/日志

- 旧 `MetricReport` JSON：缺新字段 → `None`；`ks_oot` 继续可读。
- 旧 `trajectory_*.json`：枚举值合法 → 可加载；`TrajectoryResult` 新增值不影响旧值。
- 旧审计 `round_*.json`：缺 `credit` → 不补造，报告显示 “—”。
- 新审计：`credit` 为对象（而非列表），并附 `recipe`；最终 test 记录 `extra["test_eval"]`。

### 11.4 行为差异（显式告知）

- `ks_oot` 在运行期等于 `ks_val`（便于旧代码），finalize 后等于 `ks_test`。任何消费方若要区分，必须读 `ks_val/ks_test`；报告中增加脚注。
- 默认 `best_of_n=1`（成本）；开启 best-of-N 时也只在 validation 上评分。
- v8 下 `ModelEval/Explanation` 不出现在 canonical prompt；旧 `--legacy-actions` 可恢复。

---

## 12. 测试计划

### 12.1 现有测试（必须全绿，82）

- 不删不改语义；仅在必要处补上下文键（`val_df`/`report.ks_val`）以适配新路径。
- `tests/test_hr_fixes.py` 的假客户端需能识别 Adapt 的 system prompt；不得改变原有断言含义。

### 12.2 需要修改的旧测试（清单，不写代码）

| 文件 | 原因 | 修改点 |
|---|---|---|
| `tests/test_orchestrator.py` | `_make_orchestrator` 缺 `val_df`/`ks_val` | context 增 `val_df`；`report.ks_val`；断言 `_score_candidate` 仍返回 float |
| `tests/test_hr_fixes.py` | 假客户端只识别旧 system prompt；HR-8 用 `ks_oot` | 增加 Adapt prompt 分支；`test_hr8_*` 同时覆盖 `ks_val`；保持旧断言 |
| `tests/test_edge_cases.py` | 旧 DataSelect/FeatureFilter 直接调用 | 仅补 import 兼容；确保 deprecation warning 不升级为 error |
| `tests/test_rules.py` | 需覆盖 Adapt 的规则路径 | 增加 `Adapt(cohort)`/`Adapt(reweight)` 用例；旧 DataSelect 用例保留 |
| `tests/test_trajectory.py` | 新增枚举值 | 增加 `PATIENCE_STOPPED` roundtrip；旧用例不变 |
| `tests/test_fusion.py` | canonical 动作变化 | 增加 `Adapt` 候选校验/选择；旧用例不变 |

### 12.3 新增测试（建议 24 个）

| 文件 | 用例 | 断言要点 |
|---|---|---|
| `test_v8_types.py` | 1 枚举别名 | 新 canonical + 旧成员共存；`AgentType("DataSelect")` 可用 |
| 同上 | 2 Recipe/Credit 序列化 | 缺字段宽容；enum 转值；JSON 可 dump |
| 同上 | 3 MetricReport 兼容 | 旧 dict 反序列化新字段为 `None` |
| `test_v8_split.py` | 4 时间切分 | val 全早于 test；无交集；比例 |
| 同上 | 5 样本不足回退 | `test_available=False`，不抛 |
| 同上 | 6 选择不读 test（探针） | 轮次内读 test 即失败；finalize 只读一次 |
| `test_v8_accept_rollback.py` | 7 接受 | Δ>δ 且护栏通过 → 快照更新 |
| 同上 | 8 回滚完整 | feature/strategy/cohort/report/model 恢复；计数 +1 |
| 同上 | 9 护栏不过不接受 | PSI 超阈 → 回滚 |
| `test_v8_patience.py` | 10 patience 停止 | K 轮无 best → `PATIENCE_STOPPED` |
| 同上 | 11 best 重置计数 | 出现新 best → 计数 0 |
| `test_v8_credit.py` | 12 credit 字段 | 必含 round/action/mode/params/delta/accepted/model/eval_set=val |
| 同上 | 13 prompt 注入 | `orchestrator_user` 含信用摘要 |
| 同上 | 14 重复负贡献抑制 | 达阈值 → banned/重生成 |
| 同上 | 15 空转抑制 | Adapt mode / TrainStrategist 连续无提升 → stalled |
| `test_v8_adapt.py` | 16 mode 分派 | cohort/reweight/calibrate/adapt_train 行为 |
| 同上 | 17 calibrate 确定性 | prior/isotonic 单调/Spearman 保序；单类回退 |
| 同上 | 18 reweight | time_decay 越近权重越大；density ratio 和为 1；失败回退 1 |
| 同上 | 19 adapt_train 桩 | 不改状态；flag `adapt_train_stub=True` |
| `test_v8_feature_prefilter.py` | 20 预筛 | 高 PSI 删除；LLM 增量合并；最小特征数 |
| `test_v8_metrics.py` | 21 双口径报告 | 含 ks_val/ks_test/auc/校准 KS/prevalence |
| 同上 | 22 校准后 KS 说明 | 单调校准 KS 不变；prior correction 可改变 |
| `test_v8_compat.py` | 23 旧轨迹/旧报告 | `load_trajectory`/`metric_report_from_dict` 不炸 |
| 同上 | 24 legacy 开关 | `LEGACY_ACTIONS=1` 旧动作执行；`V8_ENABLED=0` 关闭新行为 |
| `test_v8_smoke.py` | 25 假 LLM 全链路 | 跑满小 tmax；日志含 credit；finalize test 一次 |
| 同上 | 26 结果枚举 | TRI/TMAX/PATIENCE 合法 |

（实际可 24–26 个；AC 要求 ≥20。）

### 12.4 集成/smoke

- **集成**：`tests/test_v8_smoke.py` 用合成帧 + `_FakeClient`，覆盖 `FeatureSelect→Adapt(calibrate)→TrainStrategist→Terminate`。
- **烟测**：
  - 离线：`pytest -q tests/test_v8_*.py`
  - 真实/假 LLM：`python3 -m experiments.run_refresh --scenario mild_stable_0 --subset 2000 --tmax 3 --best-of-n 1`
  - 检查：`logs/mild_stable_0/round_*.json` 有 `credit`；`final_test_eval` 一次；无密钥。
- **不跑**：80 轮长实验、BO/bandit、完整 adapt_train。

---

## 13. 观测与日志字段

每轮 `round_<t>.json` 增加：

```json
{
  "credit": {
    "round": 3, "action": "Adapt", "mode": "calibrate",
    "params": {"method": "prior"}, "ks_val_before": 0.301,
    "ks_val_after": 0.305, "delta_ks_val": 0.004,
    "accepted": true, "rolled_back": false,
    "guardrails_ok": true, "target_met": false,
    "model_used": "GLM-5.3-Flash", "eval_set": "val",
    "suppressed": false, "suppress_reason": ""
  },
  "recipe": {"recipe_id": "r3-adapt-calibrate", "feature_cols": ["..."], "strategy": "base", "...": "..."}
}
```

finalize 额外：

```json
{"test_eval": {"ks_test": 0.298, "auc_test": 0.71, "psi_test": 0.02,
               "ks_test_calibrated": 0.298, "bad_rate_test": 0.12,
               "sample_sizes": {"test": 4000}, "available": true}}
```

报告（Markdown）至少列：`KS_train/KS_val/KS_test/AUC_val/AUC_test/KS_test_calibrated/bad_rate_train/val/test`、`rollback_count`、`patience`、`credit` 摘要、prevalence 风险说明。

---

## 14. 回退方案

| 层级 | 操作 | 效果 |
|---|---|---|
| 运行时（推荐） | `V8_ENABLED=0` | 关闭 OOT 切 test、accept/rollback、patience、credit 抑制；恢复 v7 选择与终止 |
| 运行时（动作） | `LEGACY_ACTIONS=1` 或 `--legacy-actions` | prompt/执行保留旧六专家；新 Adapt 仍可用 |
| 运行时（单点） | `FEATURE_PREFILTER=0` / `REWEIGHT_MODE=none` / `CALIBRATE_MODE=none` / `ADAPT_TRAIN_ENABLED=0` | 关闭对应确定性动作 |
| 代码层 | 删除/绕过 `AdaptAgent` 注册，`_agent_for` 回旧映射 | 旧六专家路径可用 |
| 数据层 | 旧日志/轨迹不迁移；新字段默认值兼容 | 报告可回读 |
| 生产配置 | 不触碰 `/root/.env`；仅 CLI/env 覆盖 | 无生产副作用 |

回退验收：`V8_ENABLED=0` 下跑现有 82 测试 + `run_refresh` 旧 smoke，行为与 v7 一致（除新增字段为 `None`）。

---

## 15. 风险与技术债

1. **validation 噪声**：前段 OOT 样本少时接受/回滚抖动；用 `OOT_MIN_SPLIT` + `accept_delta` + 可选 bootstrap（v9）。
2. **快照浅拷贝假设**：专家必须“替换”而非就地改 DataFrame/feature_cols；若未来新增就地修改专家，需改深拷贝。实现前在 `AdaptAgent`/`FeatureSelectAgent` 明确“替换语义”。
3. **校准器依赖**：优先 sklearn；缺失时纯 numpy 回退（prior correction 恒等、isotonic 用分箱近似）；必须记录 flag。
4. **KS 口径混淆**：`ks_oot` 双语义（运行期=val，final=test）是兼容妥协；报告/审计必须显式 `ks_val/ks_test`，并在文档/输出加脚注。
5. **legacy 分叉**：canonical 化与 legacy 路径双份逻辑，测试需覆盖矩阵，防止回归。
6. **成本**：专家收敛应降低调用；若 prompt 注入 credit 过长，按 `CREDIT_PROMPT_LIMIT` 截断。

---

## 16. 附录：关键接口签名（约定）

```python
# types.py
def recipe_from_dict(d: dict) -> Recipe: ...
def metric_report_from_dict(d: dict) -> MetricReport: ...

# orchestrator.py
def _split_oot(self, oot_df) -> tuple[pd.DataFrame, pd.DataFrame | None, dict]: ...
def _refit_and_eval(self) -> None: ...
def _finalize_test_eval(self) -> MetricReport | None: ...
def _decision_ks(self, obj) -> float: ...
def _snapshot(self) -> dict: ...
def _restore(self, snap: dict) -> None: ...
def _accept_or_rollback(self, state, outcome, entry) -> bool: ...
def _canonicalize_plan(self, plan: Plan) -> Plan: ...
def _apply_stall_suppression(self, plan: Plan) -> tuple[Plan, str | None]: ...

# prompts.py
def action_enum(legacy: bool = False) -> list[str]: ...
def orchestrator_user(state, retry_msgs=None, few_shot_text="",
                      history_text="", credit_text="",
                      legacy_actions=False) -> str: ...
def adapt_system(mode: str) -> str: ...
def adapt_user(state, mode: str, typed: dict | None = None) -> str: ...

# agents/adapt.py
class AdaptAgent(Specialist):
    def execute(self, context: dict) -> Outcome: ...

# data/reweight.py
def time_decay_weights(dates, half_life_days: int) -> "np.ndarray": ...
def density_ratio_weights(train_X, ref_X, clip: float = 10.0) -> "np.ndarray": ...

# models/calibration.py
def fit_isotonic(scores, y): ...
def fit_platt(scores, y): ...
def apply_calibrator(calibrator, scores): ...
```

所有新增函数遵循：**无全局可变状态、失败可降级、可 JSON 序列化、可单测**。
