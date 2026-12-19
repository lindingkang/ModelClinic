"""专家层（v8 收敛：3 可执行专家 + Terminate；ModelEval/Explanation 内部化）。

对外 canonical 动作：FeatureSelect / TrainStrategist / Adapt / Terminate。
DataSelect / FeatureFilter / ModelEval / Explanation 保留为 deprecated 别名
（旧轨迹/旧测试可读；`LEGACY_ACTIONS=1` 时可执行旧语义）。
"""
from .base import Specialist
from .data_select import DataSelectAgent
from .feature_select import FeatureSelectAgent
from .feature_filter import FeatureFilterAgent, filter_features
from .train_strategist import TrainStrategistAgent
from .model_eval import ModelEvalAgent, compute_metrics, compute_eval_report
from .explanation import ExplanationAgent, summarize
from .adapt import AdaptAgent, normalize_mode

CANONICAL_AGENTS = ("FeatureSelect", "TrainStrategist", "Adapt", "Terminate")

__all__ = [
    "Specialist",
    "CANONICAL_AGENTS",
    # v8 canonical
    "FeatureSelectAgent",
    "TrainStrategistAgent",
    "AdaptAgent",
    "normalize_mode",
    # deprecated（兼容保留）
    "DataSelectAgent",
    "FeatureFilterAgent",
    "filter_features",
    "ModelEvalAgent",
    "compute_metrics",
    "compute_eval_report",
    "ExplanationAgent",
    "summarize",
]
