"""六专家（FR-1~6），只与 Orchestrator 通信，彼此绝不直连。

- DataSelect / FeatureSelect / TrainStrategist / Explanation：LLM（输出结构化结果）
- FeatureFilter / ModelEval：确定性纯函数
"""
from .base import Specialist
from .data_select import DataSelectAgent
from .feature_select import FeatureSelectAgent
from .feature_filter import FeatureFilterAgent, filter_features
from .train_strategist import TrainStrategistAgent
from .model_eval import ModelEvalAgent, compute_metrics
from .explanation import ExplanationAgent

__all__ = [
    "Specialist",
    "DataSelectAgent",
    "FeatureSelectAgent",
    "FeatureFilterAgent",
    "filter_features",
    "TrainStrategistAgent",
    "ModelEvalAgent",
    "compute_metrics",
    "ExplanationAgent",
]