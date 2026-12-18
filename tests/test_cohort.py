"""cohort DSL 解释执行（FR-1 / 决策 3）。"""
import numpy as np
import pandas as pd
import pytest

from src.acrm.data.cohort import interpret, validate_spec
from src.acrm.types import GuardrailViolation, RuleType


def _df():
    n = 100
    rng = np.random.RandomState(0)
    df = pd.DataFrame({
        "issue_d": pd.to_datetime("2015-01-01") + pd.to_timedelta(np.arange(n), unit="D"),
        "annual_inc": rng.normal(60000, 20000, n),
        "home_ownership": rng.choice(["MORTGAGE", "RENT", "OWN"], n),
        "grade": rng.choice(["A", "B", "C", "D"], n),
    })
    return df


def test_interpret_obs():
    df = _df()
    cutoff = pd.to_datetime("2015-01-01") + pd.to_timedelta(50, unit="D")
    out = interpret({"obs_window": 30, "perf_window": None, "cohort_filter": None},
                    df, cutoff)
    # issue_d 应为 [cutoff-30d, cutoff] 范围内
    lo = cutoff - pd.to_timedelta(30, unit="D")
    assert out["issue_d"].min() >= lo
    assert out["issue_d"].max() <= cutoff


def test_interpret_filter():
    df = _df()
    spec = {
        "obs_window": None, "perf_window": None,
        "cohort_filter": {
            "op": "and", "children": [
                {"op": "or", "children": [
                    {"field": "home_ownership", "op": "eq", "value": "MORTGAGE"},
                    {"field": "home_ownership", "op": "eq", "value": "OWN"},
                ]},
                {"field": "annual_inc", "op": "gte", "value": 50000},
            ],
        },
    }
    out = interpret(spec, df, pd.to_datetime("2016-01-01"))
    expect = ((df["home_ownership"].isin(["MORTGAGE", "OWN"])) & (df["annual_inc"] >= 50000))
    assert len(out) == int(expect.sum())


def test_interpret_not():
    df = _df()
    spec = {"obs_window": None, "perf_window": None,
            "cohort_filter": {"op": "not", "children": [
                {"field": "grade", "op": "eq", "value": "A"}]}}
    out = interpret(spec, df, pd.to_datetime("2016-01-01"))
    expect = df["grade"] != "A"
    assert len(out) == int(expect.sum())


def test_leakage_field():
    df = _df()
    df["total_pymnt"] = 0.0
    spec = {"obs_window": None, "perf_window": None,
            "cohort_filter": {"op": "eq", "field": "total_pymnt", "value": 0}}
    with pytest.raises(GuardrailViolation) as ei:
        interpret(spec, df, pd.to_datetime("2016-01-01"))
    assert ei.value.rule == RuleType.LEAKAGE


def test_obs_window_over_limit():
    df = _df()
    spec = {"obs_window": 120, "perf_window": None, "cohort_filter": None}
    with pytest.raises(GuardrailViolation) as ei:
        interpret(spec, df, pd.to_datetime("2016-01-01"), max_obs_window_days=90)
    assert ei.value.rule == RuleType.OBS_WINDOW


def test_interpret_empty_result():
    # 边界：过滤条件命中 0 行 -> 返回空 DataFrame（不抛错，交由上层 MIN_SAMPLE 拦截）
    df = _df()
    spec = {"obs_window": None, "perf_window": None,
            "cohort_filter": {"op": "eq", "field": "annual_inc", "value": -1}}
    out = interpret(spec, df, pd.to_datetime("2016-01-01"))
    assert isinstance(out, pd.DataFrame)
    assert len(out) == 0