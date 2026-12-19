"""核心数据结构定义（TRD §3）。

全部为 dataclass，字段级与 TRD 对齐；测试按字段名断言。
同时提供 JSON 序列化/反序列化辅助（用于轨迹与审计落盘）。
"""
from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field, asdict, fields, is_dataclass
from typing import Any, Optional


# ---------------------------------------------------------------------------
# 枚举
# ---------------------------------------------------------------------------
class AgentType(str, enum.Enum):
    """动作/计划的目标专家枚举（Action.agent / Plan.action）。

    v8：对外 canonical 动作为 FeatureSelect / TrainStrategist / Adapt / Terminate；
    DataSelect / FeatureFilter / ModelEval / Explanation 保留为 deprecated 别名，
    仍可解析与反序列化（旧轨迹可读）。
    """

    # ---- v8 canonical ----
    FEATURE_SELECT = "FeatureSelect"
    TRAIN_STRATEGIST = "TrainStrategist"
    ADAPT = "Adapt"
    TERMINATE = "Terminate"

    # ---- deprecated aliases（保留可解析/可反序列化）----
    DATA_SELECT = "DataSelect"
    FEATURE_FILTER = "FeatureFilter"
    MODEL_EVAL = "ModelEval"
    EXPLANATION = "Explanation"

    UNKNOWN = "Unknown"                  # BUG-8：未知动作哨兵（不静默当成 TERMINATE）


class RuleType(str, enum.Enum):
    """Rule Stream 四条硬约束（FR-7）。"""

    FEATURE_PSI = "FEATURE_PSI"
    OBS_WINDOW = "OBS_WINDOW"
    LEAKAGE = "LEAKAGE"
    MIN_SAMPLE = "MIN_SAMPLE"
    MODEL_PSI = "MODEL_PSI"        # HR-8：模型级(部署)PSI 硬门槛，纳入 CheckGuardrails


class TrajectoryResult(str, enum.Enum):
    """刷新轨迹结果（TRD §3.1）。"""

    CONVERGED = "CONVERGED"
    TERMINATED = "TERMINATED"
    HUMAN_HANDOVER = "HUMAN_HANDOVER"
    TMAX_EXCEEDED = "TMAX_EXCEEDED"
    PATIENCE_STOPPED = "PATIENCE_STOPPED"   # v8 新增：连续 K 轮无新 best


# ---------------------------------------------------------------------------
# 状态 / 动作 / 结果
# ---------------------------------------------------------------------------
@dataclass
class State:
    """s_t：模型健康快照（TRD §3.1）。"""

    scenario_id: str = ""
    round: int = 0
    ks_train: float = 0.0
    ks_oot: float = 0.0
    psi_oot: float = 0.0
    gap: float = 0.0
    auc_oot: Optional[float] = None
    unstable_features: list = field(default_factory=list)   # [{name, psi}, ...]
    obs_window: int = 0
    cohort_size: int = 0
    feature_count: int = 0
    flags: dict = field(default_factory=dict)               # 诊断标志
    # ---- v8 扩展（默认值保证旧反序列化不炸）----
    ks_val: Optional[float] = None          # validation KS（决策口径）
    ks_test: Optional[float] = None         # test KS（仅 finalize 写入）
    recipe_id: str = ""
    accepted: Optional[bool] = None
    rollback_count: int = 0
    rounds_since_best: int = 0


@dataclass
class Action:
    """a_t：语义动作（TRD §3.1）。"""

    agent: AgentType = AgentType.TERMINATE
    intent: str = ""
    config: dict = field(default_factory=dict)
    raw: Optional[str] = None           # LLM 原始输出动作语义文本（审计留痕）


@dataclass
class Outcome:
    """o_t：结构化执行结果（TRD §3.1）。"""

    updated_metrics: dict = field(default_factory=dict)     # MetricReport 的 dict 形
    diagnostic_flags: dict = field(default_factory=dict)
    sample_size_delta: int = 0
    feature_count_delta: int = 0
    detail: str = ""


@dataclass
class Step:
    """三元组 ⟨s_{t-1}, a_t, o_t⟩（TRD §3.1）。"""

    round: int = 0
    state: State = field(default_factory=State)
    action: Action = field(default_factory=Action)
    outcome: Outcome = field(default_factory=Outcome)


@dataclass
class DriftTrigger:
    """漂移触发信号（对齐附录 E.4 [DRIFT_TRIGGER]）。"""

    ks_base: float = 0.0
    ks_trigger: float = 0.0
    delta: float = 0.0
    psi_trigger: float = 0.0
    date: str = ""


@dataclass
class Trajectory:
    """完整刷新轨迹（TRD §3.1）。"""

    scenario_id: str = ""
    trigger: DriftTrigger = field(default_factory=DriftTrigger)
    steps: list = field(default_factory=list)   # list[Step]
    result: TrajectoryResult = TrajectoryResult.TMAX_EXCEEDED


# ---------------------------------------------------------------------------
# 计划 / 校验 / 报告
# ---------------------------------------------------------------------------
@dataclass
class Plan:
    """Orchestrator 单步输出 + 最佳候选（TRD §3.2）。

    HR-2：Orchestrator 只产出「路由动作 + 高层语义意图」；具体产物（特征清单/cohort SQL/
    具体 strategy）由子 agent 依据自身 typed input 决定。`config` 仅保留为可选路由提示
    （兼容回放/单测），生产流程不再承载子 agent 产物。
    """

    action: AgentType = AgentType.TERMINATE
    intent: str = ""                       # 高层语义意图（如「稳定优先下恢复 KS」）
    config: dict = field(default_factory=dict)
    reasoning: str = ""
    score: Optional[float] = None          # best-of-N 偏好得分（仅 Full 档）


@dataclass
class GuardrailViolation(Exception):
    """规则流违规记录（TRD §3.2 / FR-8）。继承 Exception 以便可 raise/捕获。"""

    rule: RuleType = RuleType.FEATURE_PSI
    message: str = ""
    detail: dict = field(default_factory=dict)


@dataclass
class MetricReport:
    """结构化指标报告（TRD §3.2）。"""

    ks_train: float = 0.0
    ks_oot: float = 0.0
    psi_oot: float = 0.0
    psi_features: dict = field(default_factory=dict)
    iv_features: dict = field(default_factory=dict)
    gap: float = 0.0
    auc_oot: float = 0.5
    sample_sizes: dict = field(default_factory=dict)   # {train, valid, oot, good, bad}
    # ---- v8 扩展（全部默认 None，旧 JSON 可读）----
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


# ---------------------------------------------------------------------------
# v8：Recipe / Adapt Spec / 信用分配
# ---------------------------------------------------------------------------
@dataclass
class AdaptSpec:
    """Adapt 动作规格（单一专家，mode 区分能力）。"""

    mode: str = "cohort"          # cohort|reweight|calibrate|adapt_train
    params: dict = field(default_factory=dict)


@dataclass
class CalibrationSpec:
    """概率校准规格（确定性）。"""

    method: str = "none"          # none|prior|isotonic|platt
    target_prevalence: Optional[float] = None
    threshold: Optional[float] = None


@dataclass
class ReweightSpec:
    """样本重加权规格（确定性）。"""

    method: str = "none"          # none|time_decay|density_ratio
    half_life_days: int = 180
    clip: float = 10.0


@dataclass
class Recipe:
    """可复现的数据/特征/训练 recipe（v8 快照与审计核心）。"""

    recipe_id: str = ""
    round: int = 0
    cohort_spec: dict = field(default_factory=dict)
    reweight: ReweightSpec = field(default_factory=ReweightSpec)
    feature_cols: list = field(default_factory=list)
    strategy: str = "base"
    calibration: CalibrationSpec = field(default_factory=CalibrationSpec)
    prefilter: dict = field(default_factory=dict)
    adapt_train: dict = field(default_factory=dict)   # v9：近期窗口/加权训练 spec


@dataclass
class CreditEntry:
    """单轮信用分配记录（eval_set 固定 val）。"""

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


@dataclass
class ScenarioConfig:
    """per-scenario 护栏配置（TRD §3.2，论文 Appendix D）。"""

    scenario_id: str = ""
    psi_threshold: float = 0.10            # 模型级(部署)PSI 硬阈值（TargetMet 用）
    feature_psi_threshold: float = 0.25    # 特征级 PSI 阈值（FeatureFilter/RuleStream 用，ADR-9）
    max_obs_window_days: int = 90
    min_sample_per_segment: int = 200
    delta_trigger: float = 0.03
    tmax: int = 10
    # HR-8：场景目标 OOT KS（TargetMet 用；None 时回退到漂移前基线 trigger.ks_base）。
    target_ks: Optional[float] = None
    # HR-3：业务硬约束——这些客群/分段不得被 DataSelect 剔除（防 reward-hacking）。
    protected_segments: list = field(default_factory=list)
    # 兼容保留（HR-8 起不再作收敛闸门）。
    target_ks_recovery_min: float = 0.0
    # 实验控制：未达标时禁止 LLM 提前终止（改为再提示继续），以便观察闭环收敛。
    continue_on_unmet_terminate: bool = False
    best_of_n: int = 3
    align_weights: tuple = (1.0, 2.0, 1.5)
    iv_weak_threshold: float = 0.0     # 0=不因 IV 硬过滤（IV 仅作排序/报告）
    # 流开关（消融用，FR-22）
    use_rules: bool = True
    use_retrieval: bool = True
    use_alignment: bool = True


# ---------------------------------------------------------------------------
# JSON 序列化辅助
# ---------------------------------------------------------------------------
def to_jsonable(obj: Any) -> Any:
    """把 dataclass / enum / numpy 标量递归转成可 JSON 序列化对象。"""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    if is_dataclass(obj):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in fields(obj)}
    # numpy 标量
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def to_dict(obj: Any) -> dict:
    """dataclass → dict（枚举已转字符串值，可安全 json.dump）。"""
    return to_jsonable(obj)


def dumps(obj: Any, indent: int = 2) -> str:
    return json.dumps(to_jsonable(obj), ensure_ascii=False, indent=indent, default=str)


# ---------------------------------------------------------------------------
# 反序列化辅助（从落盘 JSON 回读，做宽容处理）
# ---------------------------------------------------------------------------
def _coerce_enum(cls, value):
    if isinstance(value, cls):
        return value
    if value is None:
        return None
    try:
        return cls(value)
    except (ValueError, TypeError):
        # 宽容回退：找不到匹配就回退到默认
        return next(iter(cls))


def state_from_dict(d: dict) -> State:
    return State(
        scenario_id=d.get("scenario_id", ""),
        round=int(d.get("round", 0) or 0),
        ks_train=float(d.get("ks_train", 0.0) or 0.0),
        ks_oot=float(d.get("ks_oot", 0.0) or 0.0),
        psi_oot=float(d.get("psi_oot", 0.0) or 0.0),
        gap=float(d.get("gap", 0.0) or 0.0),
        auc_oot=d.get("auc_oot"),
        unstable_features=list(d.get("unstable_features", []) or []),
        obs_window=int(d.get("obs_window", 0) or 0),
        cohort_size=int(d.get("cohort_size", 0) or 0),
        feature_count=int(d.get("feature_count", 0) or 0),
        flags=dict(d.get("flags", {}) or {}),
        ks_val=_opt_float(d.get("ks_val")),
        ks_test=_opt_float(d.get("ks_test")),
        recipe_id=str(d.get("recipe_id", "") or ""),
        accepted=d.get("accepted"),
        rollback_count=int(d.get("rollback_count", 0) or 0),
        rounds_since_best=int(d.get("rounds_since_best", 0) or 0),
    )


def _opt_float(v):
    """宽容转 Optional[float]（缺字段/非法值 -> None）。"""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def metric_report_from_dict(d: dict) -> MetricReport:
    return MetricReport(
        ks_train=float(d.get("ks_train", 0.0) or 0.0),
        ks_oot=float(d.get("ks_oot", 0.0) or 0.0),
        psi_oot=float(d.get("psi_oot", 0.0) or 0.0),
        psi_features=dict(d.get("psi_features", {}) or {}),
        iv_features=dict(d.get("iv_features", {}) or {}),
        gap=float(d.get("gap", 0.0) or 0.0),
        auc_oot=float(d.get("auc_oot", 0.5) or 0.5),
        sample_sizes=dict(d.get("sample_sizes", {}) or {}),
        ks_val=_opt_float(d.get("ks_val")),
        ks_test=_opt_float(d.get("ks_test")),
        auc_val=_opt_float(d.get("auc_val")),
        auc_test=_opt_float(d.get("auc_test")),
        psi_val=_opt_float(d.get("psi_val")),
        psi_test=_opt_float(d.get("psi_test")),
        ks_test_calibrated=_opt_float(d.get("ks_test_calibrated")),
        bad_rate_train=_opt_float(d.get("bad_rate_train")),
        bad_rate_val=_opt_float(d.get("bad_rate_val")),
        bad_rate_test=_opt_float(d.get("bad_rate_test")),
        eval_set=str(d.get("eval_set", "val") or "val"),
    )


# ---------------------------------------------------------------------------
# v8 序列化辅助（宽容缺字段）
# ---------------------------------------------------------------------------
def reweight_spec_from_dict(d: dict) -> ReweightSpec:
    d = d if isinstance(d, dict) else {}
    return ReweightSpec(
        method=str(d.get("method", "none") or "none"),
        half_life_days=int(d.get("half_life_days", 180) or 180),
        clip=float(d.get("clip", 10.0) or 10.0),
    )


def calibration_spec_from_dict(d: dict) -> CalibrationSpec:
    d = d if isinstance(d, dict) else {}
    return CalibrationSpec(
        method=str(d.get("method", "none") or "none"),
        target_prevalence=_opt_float(d.get("target_prevalence")),
        threshold=_opt_float(d.get("threshold")),
    )


def recipe_to_dict(recipe: Recipe) -> dict:
    return to_jsonable(recipe)


def recipe_from_dict(d: dict) -> Recipe:
    if not isinstance(d, dict):
        return Recipe()
    feats = d.get("feature_cols", [])
    return Recipe(
        recipe_id=str(d.get("recipe_id", "") or ""),
        round=int(d.get("round", 0) or 0),
        cohort_spec=dict(d.get("cohort_spec", {}) or {}),
        reweight=reweight_spec_from_dict(d.get("reweight")),
        feature_cols=list(feats or []),
        strategy=str(d.get("strategy", "base") or "base"),
        calibration=calibration_spec_from_dict(d.get("calibration")),
        prefilter=dict(d.get("prefilter", {}) or {}),
        adapt_train=dict(d.get("adapt_train", {}) or {}) if isinstance(d.get("adapt_train", {}), dict) else {},
    )


def credit_entry_to_dict(entry: CreditEntry) -> dict:
    return to_jsonable(entry)


def credit_entry_from_dict(d: dict) -> CreditEntry:
    if not isinstance(d, dict):
        return CreditEntry()
    return CreditEntry(
        round=int(d.get("round", 0) or 0),
        action=str(d.get("action", "") or ""),
        mode=str(d.get("mode", "") or ""),
        params=dict(d.get("params", {}) or {}),
        ks_val_before=float(d.get("ks_val_before", 0.0) or 0.0),
        ks_val_after=float(d.get("ks_val_after", 0.0) or 0.0),
        delta_ks_val=float(d.get("delta_ks_val", 0.0) or 0.0),
        accepted=bool(d.get("accepted", False)),
        rolled_back=bool(d.get("rolled_back", False)),
        guardrails_ok=bool(d.get("guardrails_ok", True)),
        target_met=bool(d.get("target_met", False)),
        model_used=str(d.get("model_used", "") or ""),
        eval_set=str(d.get("eval_set", "val") or "val"),
        suppressed=bool(d.get("suppressed", False)),
        suppress_reason=str(d.get("suppress_reason", "") or ""),
    )