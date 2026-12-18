"""补充边界用例（TRD §7 未覆盖的边界 + TRD §10 泄露三条路径）。

- 空 cohort 训练路径（DataSelect 空结果回退，不触发下游训练崩溃）
- 泄露列出现在「训练特征」路径（plan.config.feature_cols / add / keep）也命中 LEAKAGE
- 常数特征 / 单类别 y 在 FeatureFilter 中的行为
"""
import numpy as np
import pandas as pd
import pytest

from src.acrm.types import Plan, AgentType, RuleType, ScenarioConfig
from src.acrm.knowledge.rules import validate
from src.acrm.agents.data_select import DataSelectAgent
from src.acrm.agents.feature_filter import filter_features


def _pool_df():
    n = 50
    return pd.DataFrame({
        "issue_d": pd.to_datetime("2015-01-01") + pd.to_timedelta(np.arange(n), unit="D"),
        "annual_inc": np.arange(n, dtype=float),
        "y": [0, 1] * (n // 2),
    })


def test_data_select_empty_cohort_fallback():
    # 空 cohort：解释执行命中 0 行 -> 回退到 pool_df，避免下游训练空集崩溃
    df = _pool_df()
    cfg = ScenarioConfig(max_obs_window_days=1460, min_sample_per_segment=5)
    ctx = {
        "cfg": cfg,
        "state": None,
        "pool_df": df,
        "cutoff": "2015-03-01",
        "train_df": df,
        "config": {"cohort_filter": {"op": "eq", "field": "annual_inc", "value": -1}},
    }
    outcome = DataSelectAgent().execute(ctx)
    assert len(ctx["train_df"]) == len(df)          # 回退到 pool，非空
    assert outcome.sample_size_delta == 0


def test_leakage_training_feature_path():
    # 泄露列出现在「训练特征」（feature_cols/add/keep 键）路径，均命中 LEAKAGE（TRD §10 三条路径之一）
    for key in ("features", "feature_cols", "selected_features", "add", "keep"):
        plan = Plan(action=AgentType.FEATURE_SELECT, config={key: ["total_pymnt"]})
        v = validate(plan, {"cfg": ScenarioConfig()})
        assert any(x.rule == RuleType.LEAKAGE for x in v), f"键 {key} 未命中 LEAKAGE"


def test_leakage_nested_cohort_field():
    # cohort_filter 递归嵌套里的字段也要被遍历到（and/or/not 多级嵌套）
    plan = Plan(action=AgentType.DATA_SELECT, config={
        "cohort_filter": {
            "op": "and", "children": [
                {"op": "not", "children": [
                    {"op": "eq", "field": "hardship_flag", "value": "N"}]},
                {"field": "grade", "op": "in", "value": ["A", "B"]},
            ]}})
    v = validate(plan, {"cfg": ScenarioConfig()})
    assert any(x.rule == RuleType.LEAKAGE for x in v)


def test_feature_filter_missing_columns():
    # 候选特征不在 train/oot -> 以 MISSING 剔除，不 crash
    train = pd.DataFrame({"a": [1.0], "y": [0]})
    oot = pd.DataFrame({"a": [2.0]})
    kept, removed = filter_features(["a", "ghost"], train, oot, y_col="y")
    assert "ghost" in {r["name"] for r in removed}
    assert any(r["reason"] == "MISSING" for r in removed)


def test_feature_filter_single_class_y():
    # 单一类别训练标签：IV/PSI 仍可算（IV 返回 0.0），过滤不抛错
    train = pd.DataFrame({"a": np.arange(50), "y": [1] * 50})
    oot = pd.DataFrame({"a": np.arange(50)})
    kept, removed = filter_features(["a"], train, oot, y_col="y",
                                    psi_threshold=0.20, iv_weak_threshold=0.02)
    # 单类别 -> IV=0.0 弱特征 -> IV 剔除
    assert "a" in {r["name"] for r in removed}