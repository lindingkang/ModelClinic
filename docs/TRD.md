# ACRM 复现项目 · 技术设计文档（TRD）

## 1. 文档信息

| 项 | 内容 |
|---|---|
| 文档名 | ACRM 复现项目 技术设计文档 |
| 版本 | v1.0 |
| 作者 | 子 agent#1（产品经理兼技术负责人） |
| 日期 | 2026-12-17 |
| 状态 | 待实现（开发子 agent#2 按此实现，测试子 agent#3 按 §7 写用例） |
| 上游依赖 | `docs/PRD.md`（FR 需求）、`docs/02_决策记录.md`（ADR-1~5，硬约束）、`docs/00_上下文与技术决策.md`（架构事实）、`docs/01_数据探查笔记.md`（数据 schema）、`config/settings.py`（本设计扩展其配置） |
| 论文对齐 | 术语 State/Action/Outcome/Orchestrator/Specialist/Rule+Retrieval+Alignment Stream 与 ACRM 论文一致；轨迹序列化对齐论文 Appendix E.4；执行样例对齐 Appendix C |

> 本文不写完整实现代码（实现归开发），但给出**字段级数据结构 + 接口签名 + 伪代码 + 边界情形处理**，目标是开发拿到直接实现、测试直接写用例。所有模块间依赖与 PRD §5.11 一致。

---

## 2. 总体架构与目录结构

### 2.1 数据流总览

```
[data] raw gz → 标签映射(ADR-2) → 泄露清单(FR-18) → 特征扩张Phase0(FR-19)
       → 漂移分析/事件构造(ADR-1/FR-20) → ScenarioConfig(事件集固化)
                                                          │
[主循环 orchestrator] s0 ← LoadContext(event)             │
       └─ knowledge.fusion(Generate-Then-Validate) ─┐     │
            ├─ knowledge.rules      (Rule Stream)   │     │
            ├─ knowledge.retrieval  (Retrieval)      │ ←─ memory.index + memory.trajectory
            └─ knowledge.alignment  (no-DPO)         │     │
       └─ agents.* (六专家，仅经 Orchestrator 派发) ─┘     │
       └─ audit 落盘 (每轮 s/a/o + LLM prompt/response)    │
       └─ models.solver + models.lgbm (训练/打分)          │
       └─ metrics (KS/PSI/Gap/AUC/IV，纯函数)             │
```

控制流铁律：**Specialists 只与 Orchestrator 通信，彼此绝不直连**（FR-6b）；确定性组件（FeatureFilter/ModelEval/RuleStream/metrics/solver/cohort 解释器/偏好评分器）皆纯函数（NFR-3）。

### 2.2 目录结构

```
src/acrm/
  types.py              # §3 全部核心数据结构（dataclass/pydantic 字段定义）
  metrics/
    __init__.py
    ks.py               # KS、Gap
    psi.py              # PSI（总体 + 逐特征）
    auc.py              # AUC
    iv.py               # IV（特征信息值）
    report.py           # MetricReport 组装
  data/
    __init__.py
    loader.py           # 加载 gz（151 列）
    target.py           # ADR-2 标签映射
    leakage.py          # FR-18 泄露列清单（集中维护、唯一真相源）
    feature_engineering.py  # Phase0 特征扩张（FR-19）
    drift.py            # ADR-1 时序切分/漂移分析/事件选择（FR-20）
    cohort.py           # cohort DSL 解析与解释执行
  models/
    __init__.py
    solver.py           # 语义意图 → LightGBM 超参映射（FR-4）
    lgbm.py             # LightGBM 训练 / OOT 打分封装
  llm/
    __init__.py
    client.py           # OpenAI 兼容封装（chat+embeddings，reasoning_content 处理）
    prompts.py          # 全部 prompt 模板（system/few-shot/schema）
  memory/
    __init__.py
    trajectory.py       # Trajectory/Step 序列化与落盘（FR-15/附录E.4格式）
    index.py            # numpy 余弦向量索引 + 嵌入持久化
  knowledge/
    __init__.py
    rules.py            # Rule Stream 四条硬约束判定（FR-7/FR-8）
    retrieval.py        # Retrieval Stream（FR-9）
    alignment.py        # Alignment Stream no-DPO surrogate（FR-10/FR-11）
    fusion.py           # Stream Fusion generate-then-validate（FR-12）
  agents/
    __init__.py
    base.py             # specialist 统一接口契约
    data_select.py      # FR-1
    feature_select.py   # FR-2
    feature_filter.py   # FR-3（确定性）
    train_strategist.py # FR-4
    model_eval.py       # FR-5（确定性）
    explanation.py      # FR-6
  orchestrator.py       # Algorithm 1 主循环（FR-13/FR-14）
  audit.py              # 审计轨迹落盘 + 密钥脱敏（FR-16/NFR-7）
experiments/
  drift_analysis.py     # ADR-1 漂移分析脚本，输出事件集并固化配置
  run_refresh.py        # 单次端到端刷新（AC-1）
  run_ablation.py       # 四档消融（FR-22/FR-23，AC-2）
  report.py             # 报告序列化（对齐论文 Table 3 字段）
tests/                  # §7 用例清单
config/settings.py      # 扩展配置（§5）
```

### 2.3 模块依赖（与 PRD §5.11 一致）

```
metrics(FR-21) ───────────────────────────────────┬─┐
   ↓ 先于                                          │ │
leakage(FR-18) → loader/target(FR-17) → feature_eng(FR-19)   │
   ↓                                              │ │
drift/事件(FR-20, ADR-1) 需要 metrics.psi/ks        │ │
   ↓                                              │ │
rules(FR-7/8) 需要 metrics + leakage                ←┘
   ↓                                              │
memory.trajectory(FR-15) → memory.index(需要 llm.embeddings)  │
   ↓                                              │
retrieval(FR-9) 需要 memory + llm                  │
alignment(FR-10/11) 需要 metrics                    │
   ↓                                              │
fusion(FR-12) → orchestrator(FR-13/14) → agents(FR-1~6) → solver/lgbm
   ↓                                              │
experiments(FR-22/23) 复用 orchestrator + 各流开关  ←┘
```
**核心依赖链**：先 `metrics`（FR-21）→ 才有 `leakage` 之外的 FeatureFilter、偏好评分、终止判定、漂移触发；先 `memory.trajectory` → 才有 `retrieval`；先 `rules` → 才有 `fusion` → 才有 `orchestrator`。

---

## 3. 核心数据结构（`types.py`）

> 用简化 dataclass 形描述，字段级明确；runtime 可选用 `dataclasses` 或 `pydantic`（开发定，测试按字段名断言）。

### 3.1 状态 / 动作 / 结果

**`State`（s_t，模型健康快照）**
| 字段 | 类型 | 说明 |
|---|---|---|
| `scenario_id` | str | 场景标识（如 `cash_loan_behavioral`） |
| `round` | int | 当前轮次 t |
| `ks_train` / `ks_oot` | float | 训练 / OOT KS（`round==0` 时 ks_oot 为触发值） |
| `psi_oot` | float | 总体 PSI（相对生产/基线总体） |
| `gap` | float | `|ks_train - ks_oot|` |
| `auc_oot` | float \| None | OOT AUC |
| `unstable_features` | list[{name, psi}] | PSI 超阈/最高的不稳定特征（排序） |
| `obs_window` | int | 当前观察窗口（天） |
| `cohort_size` | int | 当前训练集样本量 |
| `feature_count` | int | 当前入选特征数 |
| `flags` | dict[str, bool] | 诊断标志（如 `guardrails_ok`, `target_met`） |

**`Action`（a_t，语义动作）**
| 字段 | 类型 | 说明 |
|---|---|---|
| `agent` | enum | `DataSelect`/`FeatureSelect`/`FeatureFilter`/`TrainStrategist`/`Terminate` |
| `intent` | str | 语义意图（如 `shorten_window`/`high_regularization`/`filter_unstable`） |
| `config` | dict | 动作配置（见各专家 config schema） |
| `raw` | str \| None | LLM 原始输出的动作语义文本（审计留痕） |

**`Outcome`（o_t，结构化执行结果）**
| 字段 | 类型 | 说明 |
|---|---|---|
| `updated_metrics` | MetricReport | 更新后指标 |
| `diagnostic_flags` | dict[str, bool] | 诊断标志变化 |
| `sample_size_delta` | int | 样本量变化（±） |
| `feature_count_delta` | int | 特征数变化（±） |
| `detail` | str | 人类可读摘要（对齐附录 C 的 Outcome 摘要） |

**`Step`（三元组）**：`{state: State, action: Action, outcome: Outcome}`，即 `⟨s_{t-1}, a_t, o_t⟩`。

**`Trajectory`**：`{scenario_id, trigger: DriftTrigger, steps: list[Step], result: TrajectoryResult}`。

**`DriftTrigger`**：`{ks_base: float, ks_trigger: float, delta: float, psi_trigger: float, date: str}`（对应附录 E.4 `[DRIFT_TRIGGER]`）。

**`TrajectoryResult`**（enum）：`CONVERGED` / `TERMINATED` / `HUMAN_HANDOVER` / `TMAX_EXCEEDED`。

### 3.2 计划 / 校验 / 报告

**`Plan`（Orchestrator 单步输出 + 最佳候选）**
| 字段 | 类型 | 说明 |
|---|---|---|
| `action` | enum | 同 `Action.agent` |
| `config` | dict | 动作配置 |
| `reasoning` | str | 简短理由（LLM 产出，审计用） |
| `score` | float \| None | best-of-N 中偏好评分器得分（no-DPO，仅 Full 档有） |

**`GuardrailViolation`**
| 字段 | 类型 | 说明 |
|---|---|---|
| `rule` | enum | `FEATURE_PSI`/`OBS_WINDOW`/`LEAKAGE`/`MIN_SAMPLE` |
| `message` | str | 可读报错（对齐 FR-8，如 `Rejected: 特征 'x' 的 PSI=0.14 > 0.10，请修改。`） |
| `detail` | dict | 结构化违规上下文（`feature`, `value`, `threshold` 等） |

**`MetricReport`**
| 字段 | 类型 | 说明 |
|---|---|---|
| `ks_train` / `ks_oot` | float | 训练 / OOT KS |
| `psi_oot` | float | 总体 PSI |
| `psi_features` | dict[str, float] | 逐特征 PSI |
| `iv_features` | dict[str, float] | 逐特征 IV |
| `gap` | float | `|ks_train - ks_oot|` |
| `auc_oot` | float | OOT AUC |
| `sample_sizes` | dict[str, int] | `{train, valid, oot, good, bad}` |

**`ScenarioConfig`（per-scenario guardrail profile，对应论文 Appendix D 的可配置护栏）**
| 字段 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `scenario_id` | str | — | 场景标识 |
| `psi_threshold` | float | `0.10` | 特征/总体 PSI 硬阈值（可 per-scenario 放宽，见 ADR-1/Case2） |
| `max_obs_window_days` | int | `90` | 观察窗口上限（FR-7b） |
| `min_sample_per_segment` | int | `200` | 每分段（good/bad）最小样本（FR-7d） |
| `delta_trigger` | float | `0.03` | KS 衰减触发阈值（ADR-1，事件构造与阈值解耦） |
| `tmax` | int | `10` | 最大轮数 |
| `target_ks_recovery_min` | float | `0.0` | 目标：OOT KS ≥ 触发值 + 该值（可配置） |
| `leakage_list_ref` | str | `data/leakage.py` 默认清单 | 泄露列引用 |

---

## 4. 模块设计

### 4.1 `metrics`（FR-21，全部纯函数）

统一输入约定：`scores: np.ndarray`（模型打分，越高越像"好"或"坏"须固定——**本设计固定：打分越高越像坏样本=违约，标签 `y=1` 为坏**，与 LightGBM 二分类 default 方向一致）。

**(1) KS**

```
ks_statistic(scores, y) -> float
  按 scores 降序排序 → 分十档（十分位，decile 分箱，按 scores 分位数切点）
  对每档 b: good_b = count(y==0 in b)/total_good ; bad_b = count(y==1 in b)/total_bad
  CDF_good = cumsum(good_b) ; CDF_bad = cumsum(bad_b)
  return max(|CDF_good - CDF_bad|)
```
- 边界：`total_good==0` 或 `total_bad==0`（单一类别）→ 返回 `0.0` 并记 warning（无区分度，非法数据由 caller 拦截）。
- 分箱用 `np.quantile` 十分位切点；重复切点（打分离散）时做去重，去重后有效档数 <2 → 返回 `0.0`。
- **数值对照点**：论文 Appendix C 触发值为 `KS=0.371`（从 0.412 衰减 0.041）。单测用两组已知分布构造，须能精确复现到给定 bins 定义下的值。

**(2) PSI**

```
psi(expected_scores, actual_scores, bins=10, epsilon=1e-4) -> float
  以 expected_scores 的十分位分位数确定切点（固定切点后对 actual 计数）
  对每档: exp% = n_expected_b/total_expected ; act% = n_actual_b/total_actual
  平滑: exp% == 0 or act% == 0 → 用 epsilon 替代（避免 log0 / 除0）
  return Σ (act% - exp%) * ln(act% / exp%)
```
- **逐特征 PSI** 复用同一函数：expected=基线总体该特征分箱占比，actual=OOT 该特征分布。
- 边界：`expected` 全为同一值（无信息）→ 该特征 PSI 定义为 `0.0`；`actual` 为空 → 抛错。
- **数值对照点**：论文附录 C 触发 PSI=0.14；单测构造分布须能精确复现标准 PSI 已知值。

**(3) Gap**

```
gap(ks_train, ks_oot) -> |ks_train - ks_oot|
```

**(4) AUC**

```
auc(scores, y) -> float  # ROC 面积，坏(y=1)为正类
  用 Mann–Whitney U 等价（对 score 排序求和 rank 差）或 sklearn roc_auc_score（确定性、同结果）
```
- 边界：单一类别 → 返回 `0.5`（无信息）并 warning。

**(5) IV（特征信息值，FR-3 过滤输入）**

```
iv(feature_values, y, bins=10) -> float
  feature 分箱（数值按十分位 / 类别按枚举）+ y 好坏计数
  good% = n_good_b/total_good ; bad% = n_bad_b/total_bad
  smoothing: good% or bad% ==0 → epsilon
  return Σ (good% - bad%) * ln(good% / bad%)
```
- 弱特征阈值：`IV < 0.02`（FR-3）→ FeatureFilter 剔除。

> 五者全部无 I/O、无全局状态、同输入同输出（NFR-3）。

---

### 4.2 `data`

**(1) `loader`（FR-17）**：读 `data/raw/accepted_2007_to_2018Q4.csv.gz`，返回 DataFrame（151 列、约 2.26M 行）。校验：`issue_d`、`loan_status` 存在且非空；解析 `issue_d`（`Dec-2015` → `datetime`，取月初）。

**(2) `target`（ADR-2）**：`map_target(loan_status: str) -> int | None`，映射如 ADR-2：坏=1（`Charged Off`/`Default`/`Late (31-120 days)`/`Late (120+ days)`/`Does not meet the credit policy. Status:*` 变体）；好=0（`Fully Paid`）；**其余（含 `Current`/`In Grace Period`/`Late (16-30 days)`/`Issued`/未知）返回 None 并 DROP**。产出二分类 `y`，并保留剔除统计（`drop_count`）供审计。

**(3) `leakage`（FR-18，唯一真相源）**：维护两张集中清单：
- `LEAKAGE_COLUMNS`（禁用，look-ahead）：`01_数据探查笔记` §泄露高风险列——还款表现类（`out_prncp*`/`total_pymnt*`/`total_rec_*`/`recoveries`/`collection_recovery_fee`/`last_pymnt_*`/`next_pymnt_d`）、事后查询类（`last_credit_pull_d`/`last_fico_range_*`/`policy_code`）、困难/结算类（`hardship_*`/`debt_settlement_*`/`settlement_*`/`deferral_term`/`payment_plan_start_date`/`disbursement_method`/`orig_projected_*`）。
- `USELESS_COLUMNS`（标识/自由文本）：`id`/`member_id`/`url`/`desc`/`title`/`emp_title`/`zip_code`（可保留首段，属造特征阶段决定）。
- **明确非泄露但需区分**的借款时点信用状态列（`acc_now_delinq`/`delinq_amnt`/`pub_rec*`/`collections_12_mths_ex_med`/`chargeoff_within_12_mths`）列于 `ALLOWED_HISTORY_COLUMNS`，供规则引擎/特征工程引用。
- 提供 `is_leakage(col) -> bool` 给 Rule Stream（FR-7c）、cohort 解释器、FeatureSelect 复用。

**(4) `feature_engineering`（FR-19，Phase 0 先于 agent）**：输入 151 列 DataFrame，输出 feature catalog（**目标 200–400 列**）。构造清单（全部避免泄露、只用借款时点信息）：
- **比率/债务**：`loan_amt_to_inc = loan_amnt/annual_inc`、`installment_to_inc = installment/annual_inc`、`debt_to_inc=dti`（补缺）、`revol_util` 分箱后编码。
- **FICO**：`fico_mean=(low+high)/2`、`fico_range=(high-low)`、`fico_last_minus_fico`。
- **时间/期限**：`issue_year/quarter/month`、`months_since_first_issue`、`credit_age_months = issue_d - earliest_cr_line`（月）、`term` 序数化。
- **编码类**：`grade`/`sub_grade` 序数化；`emp_length` 序数化；`home_ownership`/`verification_status`/`purpose`/`addr_state` one-hot 或 target/group-mean（**须训练期内/OOF 计算，禁 lookahead**）。
- **聚合/缺失**：信用史字段（`open_acc`/`total_acc`/`num_*`/`tot_*`）缺失计数、`open_acc/total_acc` 比、`revol_util` 分箱、`num_*` 求和组合。
- 输出 `catalog`（DataFrame/列名清单）+ 一份「构造特征 → 来源列」的说明表（审计用）。构造函数须纯函数（给定输入列 → 输出列，同种子可复现）。

**(5) `drift`（ADR-1 / FR-20，时序切分 + 漂移分析 + 事件选择）**：
- **切分**：以 `issue_d` 排序；定义 `(train_start, train_end, oot_start, oot_end)` 窗口。
- **漂移分析**：对每个候选 OOT 窗口，用 train 窗口训练的基线 LightGBM（原始特征、无 agent）在 OOT 打分，计算 KS 衰减 `Δ = ks_train_base - ks_oot`。
- **事件选择（ADR-1）**：`experiments/drift_analysis.py` 输出各时窗 KS 衰减表；**优先选 Δ≥0.03 的切分**作为主实验/消融的「刷新事件」。若普遍 <0.03：**选漂移最显著时窗**（如 2007–2009 训练 → 危机期 OOT；2015–2016 训练 → 2017–2018 OOT），δ 仍写死 0.03 作为「是否需要刷新」判据（阈值与事件构造解耦）。选定事件集固化进 `settings.py`（`DRIFT_EVENTS`）。
- 输出多场景，映射论文 Behavioral / Mild-Stable / Structural（按漂移幅度与特征类别聚类标注）。

**(6) `EVAL_SUBSET_SIZE` 子集（ADR-4）**：消融主实验用 `EVAL_SUBSET_SIZE=2000` 量级抽样（分层按 `y`），事件在子集上训练/评估；完整精度留给 AC-1 单次端到端刷新。

---

### 4.3 `cohort` DSL（FR-1 / 决策 3，禁裸 SQL）

**Schema（DataSelect 的 `cohort_filter` 结构化 JSON）**：
```jsonc
{
  "obs_window": 90,              // int 天，训练集取「截断日前 obs_window 天内放款」的样本
  "perf_window": 12,             // int 月，仅保留「截断日前至少 perf_window 月成熟」的样本（标签已出清）
  "cohort_filter": {             // 可空；递归过滤语法
    "op": "and" | "or" | "not",
    "children": [ ... ],
    // 叶子：
    // { "field": "home_ownership", "op": "in",     "value": ["MORTGAGE"] }
    // { "field": "annual_inc",     "op": "gte",    "value": 50000 }
    // { "field": "grade",          "op": "not_in", "value": ["G","H"] }
  }
}
```
支持算子：`eq/neq/in/not_in/gt/gte/lt/lte/between/is_null/not_null`。

**约束（解释器强制）**：
1. `field` 必须在「非泄露、非无用列」白名单内；命中 `LEAKAGE_COLUMNS` → 抛 `GuardrailViolation(LEAKAGE)`。
2. `obs_window` ≤ `ScenarioConfig.max_obs_window_days`，否则 Rule Stream 拦截。
3. 全 `pandas` 布尔掩码解释执行；**无字符串拼接 SQL，零注入面**。

**解释器伪代码**：
```
interpret(cohort_spec, df, cutoff_date) -> df_subset | raises GuardrailViolation
  mask_obs  = (issue_d >= cutoff - obs_window days)
  mask_perf = (months_between(issue_d, cutoff) >= perf_window)
  mask_f    = eval_node(cohort_filter)   # 递归得 bool Series；字段先过白名单/泄露校验
  return df[mask_obs & mask_perf & mask_f]

eval_node(node):
  if node.op in {and,or,not}: 组合子节点的 mask
  else: 按 field 取列 → cmp(op, value) → bool Series
```

---

### 4.4 `models/solver`（FR-4）与 `models/lgbm`

**语义意图 → LightGBM 超参映射表（确定性，纯函数）**：

| 语义意图 `strategy` | num_leaves | min_child_samples | lambda_l1 | lambda_l2 | feature_fraction | bagging_fraction | 意图说明 |
|---|---|---|---|---|---|---|---|
| `base` | 31 | 20 | 0.0 | 0.0 | 1.0 | 1.0 | 默认基线 |
| `high_regularization` | 16 | 50 | 1.0 | 1.0 | 0.7 | 0.8 | 抗过拟合、优先泛化（附录 C Round3） |
| `generalization` | 24 | 30 | 0.5 | 0.5 | 0.8 | 0.8 | 中度正则、压低 Gap |
| `more_capacity` | 48 | 10 | 0.0 | 0.0 | 1.0 | 1.0 | 更强拟合（仅护栏允许时） |

- `solver.map_intent(strategy: str) -> dict` 纯函数；未识别意图 → 回退 `base` 并记 warning。
- 其它训练超参（`learning_rate=0.05`、`n_estimators=500`、`objective=binary`、`metric=auc`、`random_state=SEED`、`early_stopping` 在 valid 集上）由 `lgbm` 封装统一设置。

**`lgbm` 封装**：
```
train(train_df, feature_cols, y_col, valid_df, strategy) -> (model, MetricReport_partial)
predict_oot(model, oot_df, feature_cols) -> scores   # 打分（越高越坏）
```
- 训练：LightGBM，labels=二分类 y；在 valid 集做 early stopping；输出训练 KS、valid KS。
- OOT 打分：不重新拟合，直接 `predict`，供 `metrics` 计算 OOT KS/PSI/Gap/AUC。

---

### 4.5 `memory`

**(1) `trajectory`（FR-15，落盘格式）**：每事件一条轨迹 JSON，路径 `logs/<scenario_id>/trajectory_<ts>.json`。序列化对齐论文 **Appendix E.4**（供 Retrieval 直接转 few-shot）：

```
{
  "scenario_id": "cash_loan_behavioral",
  "trigger": {"ks_base": 0.412, "ks_trigger": 0.371, "delta": -0.041,
              "psi_trigger": 0.14, "date": "2016-01-01"},
  "steps": [
    {
      "round": 1,
      "state": {"ks": 0.371, "psi": 0.14, "unstable_features": [...],
                "obs_window": 180, "cohort_size": 52340},
      "action": {"agent": "DataSelect", "intent": "shorten_window",
                 "config": {"obs_window": 90, "perf_window": 12,
                            "cohort_filter": {"op":"not", "children":[{"field":"...","op":"eq","value":...}]}}},
      "outcome": {"ks": 0.382, "psi": 0.12, "sample_size_delta": -0.081,
                  "detail": "New cohort size: 48,113 (-8.1%). Preliminary KS=0.382, PSI=0.12."}
    }
  ],
  "result": "CONVERGED"
}
```

**文本序列化函数 `serialize_trajectory(traj) -> str`（对齐 E.4）**：
```
[SCENARIO] <scenario_id>
[DRIFT_TRIGGER] KS dropped from <ks_base> to <ks_trigger> (delta=-<d>). PSI=<psi>. Date: <date>.
[ROUND 1]
<STATE> KS=..., PSI=..., Top unstable features: f1(PSI=..), f2(..). Observation window: ..d. Cohort size: ...
<ACTION> Agent(config=...)
<OUTCOME> <detail>
[ROUND 2] ...
[RESULT] <result>
```
该序列化是 Retrieval few-shot 与 audit 的唯一格式来源（单一实现，避免两处漂移）。

**(2) `index`（FR-9，numpy 余弦 + 嵌入）**：
- `encode_state(s0) -> np.ndarray`：调用 `Qwen3-Embedding-8B`，输入为 s0 的结构化文本（漂移幅度、受影响特征类别、场景类型）。
- 索引存 `logs/memory_index.npz`：矩阵 `vectors`（每条历史轨迹的 s0 向量）+ `meta`（轨迹 ID/场景/日期）。
- 检索：`cosine_search(qvec, k=3) -> list[(traj_id, sim)]`（numpy 归一化点积）；冷启动（空索引）返回空列表，检索前判 `vectors` 空。
- 持久化方式：`np.savez` 保存 + 可选时间戳文件，保证可审计、可增量。

---

### 4.6 `agents`（六专家，FR-1~6）

统一契约（`base.py`）：
```
execute(context: dict) -> Outcome
```
- `context` 含：`state`（当前 State）、`plan.config`（Orchestrator 下发的动作配置）、`scenario_cfg`、`df`（当前 cohort）、`catalog`（feature catalog）、`model`（当前模型，可能为 None）。
- 每个专家只做事、只返回 `Outcome`，**不自行调用其它专家**（FR-6b）。

| 专家 | 确定性/LLM | 关键逻辑 | 输出要点 |
|---|---|---|---|
| DataSelect (FR-1) | LLM | 按 `plan.config` 生成 cohort DSL，交 `cohort` 解释执行得到新训练集 | Outcome.sample_size_delta、prelim KS |
| FeatureSelect (FR-2) | LLM | 从 catalog 提名候选特征（只选/筛，不造，禁泄露列） | 候选特征清单 |
| FeatureFilter (FR-3) | **确定性纯函数** | 按逐特征 PSI>阈值、IV<0.02 剔除 | 过滤后特征 + 剔除原因 |
| TrainStrategist (FR-4) | LLM | 产出语义 `strategy`（如 `high_regularization`），**不吐数值** | 训练指令 |
| ModelEval (FR-5) | **确定性纯函数** | 聚合 `metrics` 全量 + SHAP → MetricReport | 结构化报告 |
| Explanation (FR-6) | LLM | 把 MetricReport 提炼成自然语言 `s_t`（**只出 s_t**） | State |

- FeatureFilter / ModelEval 为纯函数，输入 `(df 特征, y, thresholds)` / `(scores 各集, labels)` → 输出结构化结果，可直接单测。
- DataSelect/FeatureSelect/TrainStrategist/Explanation 走 LLM，但**输出结构化 JSON**（受 schema 约束，见 prompts）。

---

### 4.7 `knowledge`

**(1) `rules`（Rule Stream，FR-7/FR-8，确定性）**

```
validate(plan: Plan, ctx: dict) -> list[GuardrailViolation]   # 空 = pass
validate_state(state: State, cfg) -> list[GuardrailViolation]  # 终止用
```
四条硬约束判定（均纯函数）：
| 规则 | 判定 | 报错样例 |
|---|---|---|
| `FEATURE_PSI` | 任一入选特征 PSI ≥ `cfg.psi_threshold` | `Rejected: 特征 'x' 的 PSI=0.14 > 0.10，请修改。` |
| `OBS_WINDOW` | `obs_window > cfg.max_obs_window_days` | `Rejected: 观察窗口 120d 超过上限 90d。` |
| `LEAKAGE` | `plan.config` 任何字段/特征命中 `leakage.is_leakage` | `Rejected: 特征 'total_pymnt' 为泄露列，禁止使用。` |
| `MIN_SAMPLE` | good/bad 各分段的样本量 < `cfg.min_sample_per_segment` | `Rejected: 坏样本仅 120 < 200。` |

**(2) `retrieval`（Retrieval Stream，FR-9）**
```
retrieve(s0: State, index, k=3) -> list[serialized_trajectory_str]
  q = encode_state(s0)
  top3 = cosine_search(q, k)
  每个命中: 加载 trajectory → serialize_trajectory → 标记 [相似度, 场景]
  若相似度 < 0.6 → 该条标注 "弱匹配"
  返回 [轨迹文本...]（用于 few-shot）
```

**(3) `alignment`（Alignment Stream no-DPO surrogate，FR-10/FR-11，ADR-5）**

```
# 复合评分器（纯函数，确定性）
score(metric_report: MetricReport, trigger_ks: float) -> float
  Rperf = ks_oot - trigger_ks
  Cstab = metric_report.psi_oot
  Cgap  = metric_report.gap
  return 1.0*Rperf - 2.0*Cstab - 1.5*Cgap     # (α,β,γ)=(1.0,2.0,1.5)

# best-of-N 选择
select_best(plans: list[Plan], scores: list[float]) -> Plan   # 取 argmax score
```
- **每一处**（代码注释、prompt、报告）显式标注 `no-DPO surrogate`（ADR-5）；不得在结论中宣称"复现 DPO 对齐"。
- best-of-N：generate 阶段对候选计划评 N 次/评 N 选项（N 可配，默认 3），按 `score` 排序取最优下发；N=1 时等同关闭。

**(4) `fusion`（Stream Fusion generate-then-validate，FR-12）**
```
generate_then_validate(state, cfg, memory) -> Plan
  for attempt in 1..REPROMPT_MAX(=2):
    plan = orchestrator_generate(state, system=few-shot+偏好引导, ...)   # 含 best-of-N(仅Full)
    violations = rules.validate(plan, ctx)
    if violations empty: return plan
    status, retry  # 把报错 message 回填 prompt 重试
  raise FusionFailed(violations)   # 超上限 → 转审计 + 终止/转人工
```

---

### 4.8 `orchestrator`（FR-13/FR-14，Algorithm 1）

**主循环完整伪代码**：
```
run(scenario: ScenarioConfig, trigger: DriftTrigger) -> Trajectory:
  s0 = load_context(event)                       # Phase 0
  τ = []
  for t in 1..scenario.tmax:
    # Phase 1: Knowledge Synthesis
    plan = knowledge.fusion.generate_then_validate(s_{t-1})   # 内含三流
    # Phase 2: Action Execution
    if plan.action == TERMINATE: break
    a_t = parse_action(plan)                    # Plan → Action
    o_t = delegate(a_t)                         # 派发唯一 Specialist → Outcome
    # Phase 3: Memory & Update
    save_to_memory(⟨s_{t-1}, a_t, o_t⟩); audit.persist(step, llm_prompt, llm_response)
    s_t = update_state(s_{t-1}, o_t)
    # Phase 4: Termination Check
    if check_guardrails(s_t) and target_met(s_t):
      return Model_t, result=CONVERGED
  if 中途 TERMINATE: 仍需客观校验; 通过→TERMINATED 否则→HUMAN_HANDOVER
  return best_model_in(τ) or HUMAN_HANDOVER   # 最差 TMAX 兜底
```

**LLM prompt 组装（`llm/prompts.py`）**：
- `system`：① Rule Stream 硬约束（枚举式禁令，对齐论文 E.6 "You MUST NOT select any feature with PSI>0.10..."）；② 偏好引导「稳定性 > 泛化 > 原始性能」；③ 输出 JSON schema 约束。
- `few-shot`：top-3 检索轨迹（`serialize_trajectory` 文本）。
- `user`：当前状态 s_{t-1} + 累计轨迹文本，指令「输出**单步**行动计划或 TERMINATE，JSON 格式」。
- 输出 JSON schema：`{"action": "<enum>", "config": {...}, "reasoning": "..."}`。
- 单步生成（非全轨迹规划），保证闭环（对齐论文 E.6 与 Algorithm 1）。

**状态更新`update_state`**：依据 Outcome.updated_metrics + 当前 cohort/feature 状态回填 State 字段，供下一轮读入。

---

### 4.9 `llm`（client + prompts）

**`client`**（OpenAI 兼容，requests 直连）：
```
chat(messages, model, temperature=LLM_TEMPERATURE, max_tokens=LLM_MAX_TOKENS) -> str
embed(texts, model=EMBED_MODEL) -> list[np.ndarray]
```
- 端点 `{LLM_BASE_URL}/chat/completions`、`{LLM_BASE_URL}/embeddings`。
- **GLM-5.3-Flash 会先吐 `reasoning_content`**：解析时丢弃 reasoning，**只取最终 `content` 里的 JSON**；`max_tokens` 给足 4096。
- **重试**：`LLM_TIMEOUT` 超时/429/5xx 重试（可配 `LLM_RETRY=3`，指数退避）。
- **备用模型切换**：GLM 额度不足（401/429 额度码）→ 自动切 `DeepSeek`（`LLM_DS_*`），切换后重试并记审计。
- **JSON 容错**：从 content 提取首个 `{...}` 或 ```json 块，解析失败→重试一次→仍失败转 `FusionFailed`。

**每 Agent/Orchestrator 的 prompt 模板**：DataSelect/FeatureSelect/TrainStrategist/Explanation 各一段 system（角色 + 输出 schema）+ user（当前 context），集中放 `prompts.py`，保证可审计（prompt 落盘）。

---

### 4.10 `audit`（FR-16 / NFR-7）

**审计日志 schema（每轮一条，落 `logs/<scenario_id>/round_<t>.json`）**：
| 字段 | 说明 |
|---|---|
| `scenario_id`, `round`, `ts` | 标识 |
| `state` | 该轮 s |
| `action` | 该轮 a（含 `raw`） |
| `outcome` | 该轮 o |
| `llm_request` | 完整 prompt（system+few-shot+user，密钥已脱敏） |
| `llm_response` | 完整 LLM 原始返回（含 reasoning_content 留痕） |
| `violations` | 校验命中记录 |
| `model_switched` | 是否发生备用模型切换 |

**密钥脱敏（NFR-7）**：落盘前对 `llm_request` 中出现的 API Key 值替换为 `***`；审计层提供 `redact(text) -> text` 纯函数，覆盖 `LLM_API_KEY`/`LLM_DS_API_KEY`/Kaggle key；任何日志不得回写密钥。

---

## 5. 配置设计（扩展 `config/settings.py`）

新增配置项（默认值表）：

| 配置键 | 类型 | 默认值 | 说明 / 追溯 |
|---|---|---|---|
| `LLM_RETRY` | int | `3` | LLM 重试次数 |
| `EMBED_MODEL` | str | `Qwen3-Embedding-8B` | 嵌入模型（FR-9） |
| `RETRIEVAL_TOP_K` | int | `3` | 检索 top-k（FR-9） |
| `RETRIEVAL_SIM_FLOOR` | float | `0.60` | 弱匹配阈值（FR-9） |
| `BEST_OF_N` | int | `3` | best-of-N 候选数（FR-11） |
| `REPROMPT_MAX` | int | `2` | re-prompt 上限（FR-12） |
| `KS_DECAY_DELTA` | float | `0.03` | 刷新触发阈值（ADR-1） |
| `TMAX` | int | `10` | 主循环最大轮数（FR-13） |
| `PSI_THRESHOLD` | float | `0.10` | 默认 PSI 硬阈值（FR-7a） |
| `MAX_OBS_WINDOW_DAYS` | int | `90` | 观察窗口上限（FR-7b） |
| `MIN_SAMPLE_PER_SEGMENT` | int | `200` | 最小分段样本（FR-7d） |
| `IV_WEAK_THRESHOLD` | float | `0.02` | 弱 IV 剔除（FR-3） |
| `ALIGN_WEIGHTS` | tuple | `(1.0, 2.0, 1.5)` | (α,β,γ)（FR-10） |
| `SCENARIO_PROFILES` | dict | `{}` | per-scenario 覆盖（FR-7/D） |
| `DRIFT_EVENTS` | list | `[]` | 固化的事件切分集（ADR-1） |
| `N_FEATURES_TARGET_RANGE` | tuple | `(200, 400)` | 特征扩张目标（FR-19） |

> 前期 `settings.py` 的 `LLM_*`、`DATA_*`、`SEED=42`、`EVAL_SUBSET_SIZE=2000` 保持不变，仅追加。

---

## 6. 实验脚本设计（`experiments/`）

**(1) `drift_analysis.py`（ADR-1）**：扫描候选 `(train, oot)` 时间窗 → 基线 LightGBM 训练 + OOT 打分 → 输出各窗 KS 衰减表 `docs/03_漂移分析.md`（含分年违约率、特征漂移）→ 选定事件集写回 `settings.DRIFT_EVENTS` 并固化 `ScenarioConfig`。

**(2) `run_refresh.py`（AC-1）**：
```
输入: 一个 DRIFT_EVENTS 事件 + ScenarioConfig
输出: logs/<sid>/trajectory_*.json + 审计 logs + 最终 MetricReport + 结果(result)
```
单次端到端，全精度（非子集），跑通 FR-13/14 全流程，验证 AC-1.1~1.4。

**(3) `run_ablation.py`（FR-22，四档开关）**：
| 档 | Rule Stream | Retrieval | Alignment(best-of-N+偏好引导) | 数据口径（ADR-3） |
|---|---|---|---|---|
| HPO-Only | off | off | off | 固定 stale cohort + 原始特征，仅 Optuna/LightGBM |
| Rules Only | on | off | off | 护栏内可调 cohort/特征 |
| Rules+Retrieval | on | on | off | 同 Rules，加检索 few-shot |
| Full | on | on | on（no-DPO） | 三流齐全 |

- 四档统一用**同一套固定时序切分**评估；相对锚点 = **HPO-Only**（ADR-3）。
- 消融主实验用 `EVAL_SUBSET_SIZE` 子集（ADR-4）；指标阈值不变。

**(4) `report.py`（对齐论文 Table 3）**：输出每档 `{Rounds, KS, PSI, Gap}` + 相对 HPO-Only 锚点的 `{∆KS, ∆PSI, ∆Gap}`；显式标注 `Alignment=no-DPO surrogate`（ADR-5）。表格字段与 AC-2 判定一一对应。

---

## 7. 测试计划（pytest，对应 AC-3）

> 全部用例**不依赖 LLM API、不依赖 GPU**；确定性组件用合成数据断言。

| 用例 | 测什么 | 关键断言（期望） |
|---|---|---|
| `test_ks.py::test_ks_known` | 已知好坏分布打分 | KS 值与手算值一致（构造两组可分分布，assert 精确到 1e-6） |
| `test_ks.py::test_ks_single_class` | 单一类别 y | 返回 0.0 且 warning |
| `test_psi.py::test_psi_identical` | expected==actual 分布 | PSI≈0.0（<1e-4） |
| `test_psi.py::test_psi_known_shift` | 构造漂移分布 | 与标准 PSI 公式手算一致 |
| `test_psi.py::test_psi_zero_bin` | 某档 0 计数 | epsilon 平滑、无 log(0)/除 0，结果可算 |
| `test_auc.py::test_auc_known` | 已知排序 | AUC 与 roc_auc_score 一致 |
| `test_iv.py::test_iv_known` | 已知特征/标签 | IV 手算一致；弱特征 IV<0.02 可识别 |
| `test_rules.py::test_feature_psi` | 特征 PSI≥0.10 | 命中 `FEATURE_PSI` 违规 + 报错串含 `PSI=0.14 > 0.10` |
| `test_rules.py::test_obs_window` | obs_window>90 | 命中 `OBS_WINDOW`（附 per-scenario 覆盖用例） |
| `test_rules.py::test_leakage` | 用 `total_pymnt` | 命中 `LEAKAGE` |
| `test_rules.py::test_min_sample` | good/bad<最小值 | 命中 `MIN_SAMPLE` |
| `test_solver.py::test_map_intent` | high_regularization 等 | 映射表返回正确的超参字典；未识别回退 `base` |
| `test_cohort.py::test_interpret_obs` | obs_window 过滤 | 样本范围与截止日-天数一致 |
| `test_cohort.py::test_interpret_filter` | and/or/not 嵌套 | pandas 掩码与手写期望一致 |
| `test_cohort.py::test_leakage_field` | field=泄露列 | 抛 `GuardrailViolation(LEAKAGE)` |
| `test_alignment.py::test_score_weights` | 三组 MetricReport | R=1.0·Rperf−2.0·Cstab−1.5·Cgap 精确命中；排序正确（更稳/更小 Gap 更优） |
| `test_alignment.py::test_best_of_n` | 多候选 | 选中 argmax score 的计划 |
| `test_leakage.py::test_is_leakage` | 清单对照 | 每列归类正确（泄露/无用/允许历史） |
| `test_target.py::test_map_target`（ADR-2） | 各 loan_status | 坏=1/好=0/其余 None；`Current` 返回 None |

补充覆盖：`test_trajectory.py`（E.4 序列化格式含 `[SCENARIO]/[DRIFT_TRIGGER]/<STATE>/<ACTION>/<OUTCOME>`）、`test_audit.py`（`redact` 脱敏后不含密钥串）。

---

## 8. 复跑指南（0 → 报告）

```bash
# 0. 数据下载（已跑通命令）
curl -L -u "$KAGGLE_USERNAME:$KAGGLE_KEY" \
  "https://www.kaggle.com/api/v1/datasets/download/wordsforthewise/lending-club/accepted_2007_to_2018Q4.csv.gz" \
  -o data/raw/accepted_2007_to_2018Q4.csv.gz

# 1. 环境与配置：pip install 缺的依赖；确认 /root/.env 有 LLM_API_KEY / KAGGLE creds
# 2. Phase0 特征扩张 + 标签映射 + 泄露清单
# 3. 漂移分析与事件固化（ADR-1）
python -m experiments.drift_analysis
# 4. 单次端到端刷新（AC-1，全精度）
python -m experiments.run_refresh --scenario <event_id>
# 5. 渐进消融（AC-2，子集）
python -m experiments.run_ablation --all
# 6. 报告 + 单测（AC-3）
python -m experiments.report
pytest tests/ -q
```

输出目录：`logs/<scenario_id>/`（轨迹、审计）、`docs/03_漂移分析.md`、消融报告 Markdown。

---

## 9. 风险与兜底

| 风险 | 兜底 |
|---|---|
| 下载慢/中断（374MB） | 校验 gz 完整性（文件大小 392,582,231 字节）+ `gzip -t`；失败重试或走 Home Credit 回退 |
| LLM 额度不足 | 备用 DeepSeek 自动切换（`client` 内）+ 审计记录切换；控制 EVAL_SUBSET_SIZE 与消融子集 |
| Lending Club 漂移不足 0.03 | ADR-1 兜底：选最显著时窗，δ 仍写死 0.03 作判据，事件构造与阈值解耦 |
| no-DPO 替代的 Gap 追不平论文 | ADR-5：报告如实标注 `no-DPO surrogate`，不宣称复现 DPO；如实报告 Full vs 论文 Table 3 差距 |
| 特征扩张不达 200–400 列 | 如实报告实际 catalog 规模（N_FEATURES_TARGET_RANGE 仅为目标） |
| LLM 输出非 JSON | `client` JSON 容错 + 重试 → 仍失败转 FusionFailed → 转人工 |

---

## 10. 开发最容易做错 / 需测试重点盯的 3 点（供测试与评审）

1. **打分方向与指标口径不一致**：KS/PSI/Gap/AUC 的「好/坏」「expected/actual」「train/OOT」口径若与论文附录 C 数值（KS=0.371、PSI=0.14）不严格一致，消融方向会全盘错乱。务必用 `metrics` 纯函数 + 合成分布用例锁死方向（打分越高=越坏）。
2. **泄露列拦截漏网**：`look-ahead` 列若仅靠 prompt 软约束、不落到 `Rule Stream` 确定性硬拦截 + cohort/FeatureSelect 白名单，会复现论文 reward hacking。测试需覆盖「泄露列出现在 cohort_field / 特征提名 / 训练特征」三条路径都命中 `LEAKAGE`。
3. **流开关与消融口径串味**：四档消融若未严格遵循「同一固定时序切分（ADR-3）+ 子集（ADR-4）+ 全档相对 HPO-Only 锚点」，`+Retrieval 提速 / Full 稳定不失 KS` 的方向性结论无法成立。测试需断言各档只用其对应流的组装结果、且 OOT 评估窗口完全一致。