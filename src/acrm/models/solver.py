"""语义意图 -> LightGBM 超参映射（FR-4，纯函数，确定性）。

动作粒度铁律（决策 2 / FR-4）：Train Strategist 只发语义意图，不吐具体数值；
由本模块确定性映射到 LightGBM 超参集合（TRD §4.4 映射表）。
"""
from __future__ import annotations

import warnings

# 语义意图 -> 超参映射表（对齐 TRD §4.4）
_INTENT_MAP = {
    "base": {
        "num_leaves": 31, "min_child_samples": 20,
        "lambda_l1": 0.0, "lambda_l2": 0.0,
        "feature_fraction": 1.0, "bagging_fraction": 1.0,
    },
    "high_regularization": {
        "num_leaves": 16, "min_child_samples": 50,
        "lambda_l1": 1.0, "lambda_l2": 1.0,
        "feature_fraction": 0.7, "bagging_fraction": 0.8,
    },
    "generalization": {
        "num_leaves": 24, "min_child_samples": 30,
        "lambda_l1": 0.5, "lambda_l2": 0.5,
        "feature_fraction": 0.8, "bagging_fraction": 0.8,
    },
    "more_capacity": {
        "num_leaves": 48, "min_child_samples": 10,
        "lambda_l1": 0.0, "lambda_l2": 0.0,
        "feature_fraction": 1.0, "bagging_fraction": 1.0,
    },
}


def map_intent(strategy: str) -> dict:
    """把语义意图映射为 LightGBM 超参字典（纯函数）。

    未识别意图 -> 回退 `base` 并记 warning。
    """
    key = str(strategy).strip().lower()
    if key not in _INTENT_MAP:
        warnings.warn(f"solver.map_intent: 未识别意图 '{strategy}'，回退 base")
        return dict(_INTENT_MAP["base"])
    return dict(_INTENT_MAP[key])


def supported_intents() -> list:
    return sorted(_INTENT_MAP.keys())