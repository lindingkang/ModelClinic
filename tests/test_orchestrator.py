"""Orchestrator 相关（BUG-1 评分 / BUG-8 未知动作）。"""
import logging

import numpy as np
import pandas as pd
import pytest

from src.acrm.types import (Plan, AgentType, ScenarioConfig, DriftTrigger,
                            MetricReport)
from src.acrm.orchestrator import _coerce_agent, Orchestrator


def test_coerce_agent_unknown_returns_unknown(caplog):
    # BUG-8：未知动作不再静默映射为 TERMINATE，而是 UNKNOWN + 告警
    caplog.set_level(logging.WARNING)
    assert _coerce_agent(AgentType.TRAIN_STRATEGIST) is AgentType.TRAIN_STRATEGIST
    assert _coerce_agent("DataSelect") is AgentType.DATA_SELECT
    assert _coerce_agent("bogus_action") is AgentType.UNKNOWN
    assert _coerce_agent("TotallyMadeUp") is AgentType.UNKNOWN
    assert any("UNKNOWN" in r.message for r in caplog.records)


def _make_orchestrator():
    n = 60
    rng = np.random.RandomState(0)
    train = pd.DataFrame({
        "f1": rng.randn(n), "f2": rng.randn(n),
        "y": [0, 1] * (n // 2),
    })
    oot = pd.DataFrame({
        "f1": rng.randn(n), "f2": rng.randn(n),
        "y": [0, 1] * (n // 2),
    })
    scenario = ScenarioConfig(
        scenario_id="t", use_alignment=True, best_of_n=3,
        min_sample_per_segment=1, align_weights=(1.0, 2.0, 1.5),
    )
    orch = Orchestrator(scenario=scenario,
                        trigger=DriftTrigger(ks_base=0.5, ks_trigger=0.4, delta=0.1))
    orch.catalog_features = ["f1", "f2"]
    orch.context = {
        "cfg": scenario,
        "state": None,
        "trigger": orch.trigger,
        "frame": None,
        "pool_df": train,
        "cutoff": None,
        "train_df": train,
        "oot_df": oot,
        "valid_df": None,
        "catalog_features": ["f1", "f2"],
        "feature_cols": ["f1", "f2"],
        "nominated_features": ["f1", "f2"],
        "model": None,
        "strategy": "base",
        "report": MetricReport(sample_sizes={"good": 30, "bad": 30}),
        "cohort_spec": {"obs_window": 90, "perf_window": None, "cohort_filter": None},
        "psi_features": {"f1": 0.01, "f2": 0.01},
        "iv_features": {"f1": 0.1, "f2": 0.1},
    }
    return orch


def test_score_candidate_returns_float_and_no_pollution():
    # BUG-1：候选评分真正计算（方案 A 模拟滚动评估），且克隆 context 不污染主状态
    orch = _make_orchestrator()
    plan = Plan(action=AgentType.TRAIN_STRATEGIST, config={"strategy": "high_regularization"})
    orig_report = orch.context["report"]
    orig_train = orch.context["train_df"]

    sc = orch._score_candidate(plan, None)

    assert isinstance(sc, float)
    # 主 context 未被克隆污染：对象身份不变
    assert orch.context["report"] is orig_report
    assert orch.context["train_df"] is orig_train
    # 审计痕迹记录了候选评分
    assert orch.last_bon_candidates
    assert orch.last_bon_candidates[-1]["score"] == sc


def test_score_candidate_leakage_returns_none():
    # 违规候选（泄露列）不执行模拟，直接返回 None 且不污染上下文
    orch = _make_orchestrator()
    orig_report = orch.context["report"]
    plan = Plan(action=AgentType.FEATURE_SELECT, config={"features": ["total_pymnt"]})

    assert orch._score_candidate(plan, None) is None
    assert orch.context["report"] is orig_report