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
    """动作/计划的目标专家枚举（Action.agent / Plan.action）。"""

    DATA_SELECT = "DataSelect"
    FEATURE_SELECT = "FeatureSelect"
    FEATURE_FILTER = "FeatureFilter"
    TRAIN_STRATEGIST = "TrainStrategist"
    MODEL_EVAL = "ModelEval"
    EXPLANATION = "Explanation"
    TERMINATE = "Terminate"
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
    )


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
    )