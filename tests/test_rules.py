"""Rule Stream 四类判定（FR-7 / FR-8）。"""
import pytest

from src.acrm.types import Plan, ScenarioConfig, AgentType, RuleType
from src.acrm.knowledge.rules import validate, validate_state


def _cfg(**kw):
    c = ScenarioConfig(**kw)
    return c


def test_feature_psi():
    plan = Plan(action=AgentType.FEATURE_SELECT, config={"features": ["f1"]})
    ctx = {"cfg": _cfg(feature_psi_threshold=0.10), "psi_features": {"f1": 0.14}}
    v = validate(plan, ctx)
    assert any(x.rule == RuleType.FEATURE_PSI for x in v)
    m = next(x for x in v if x.rule == RuleType.FEATURE_PSI)
    assert "PSI=0.14 > 0.10" in m.message


def test_obs_window():
    plan = Plan(action=AgentType.DATA_SELECT, config={"obs_window": 120})
    v = validate(plan, {"cfg": _cfg(max_obs_window_days=90)})
    assert any(x.rule == RuleType.OBS_WINDOW for x in v)

    # per-scenario 放宽
    v2 = validate(plan, {"cfg": _cfg(max_obs_window_days=180)})
    assert all(x.rule != RuleType.OBS_WINDOW for x in v2)


def test_leakage():
    plan = Plan(action=AgentType.FEATURE_SELECT, config={"features": ["total_pymnt"]})
    v = validate(plan, {"cfg": _cfg()})
    assert any(x.rule == RuleType.LEAKAGE for x in v)

    # cohort_filter 路径
    plan2 = Plan(action=AgentType.DATA_SELECT,
                 config={"cohort_filter": {"op": "eq", "field": "recoveries", "value": 0}})
    v2 = validate(plan2, {"cfg": _cfg()})
    assert any(x.rule == RuleType.LEAKAGE for x in v2)


def test_min_sample():
    plan = Plan(action=AgentType.TRAIN_STRATEGIST, config={"strategy": "base"})
    ctx = {"cfg": _cfg(min_sample_per_segment=200),
           "sample_sizes": {"good": 100, "bad": 500}}
    v = validate(plan, ctx)
    assert any(x.rule == RuleType.MIN_SAMPLE for x in v)

    ctx2 = {"cfg": _cfg(min_sample_per_segment=200),
            "sample_sizes": {"good": 500, "bad": 500}}
    assert validate(plan, ctx2) == []