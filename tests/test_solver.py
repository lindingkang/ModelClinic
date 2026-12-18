"""solver 语义意图 -> 超参映射（FR-4）。"""
import warnings

from src.acrm.models.solver import map_intent, supported_intents


def test_map_intent():
    assert map_intent("high_regularization") == {
        "num_leaves": 16, "min_child_samples": 50,
        "lambda_l1": 1.0, "lambda_l2": 1.0,
        "feature_fraction": 0.7, "bagging_fraction": 0.8,
    }
    assert map_intent("base")["num_leaves"] == 31
    assert map_intent("more_capacity")["num_leaves"] == 48


def test_map_intent_unknown_fallback():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert map_intent("nonsense") == map_intent("base")