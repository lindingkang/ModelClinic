"""Alignment Stream no-DPO surrogate（FR-10 / FR-11）。"""
import pytest

from src.acrm.types import Plan, MetricReport, AgentType
from src.acrm.knowledge.alignment import score, select_best, DEFAULT_WEIGHTS


def _report(ks_oot, psi_oot, gap, ks_train=None):
    ks_train = ks_oot + gap if ks_train is None else ks_train
    return MetricReport(ks_train=ks_train, ks_oot=ks_oot, psi_oot=psi_oot, gap=gap)


def test_score_weights():
    trig = 0.371
    alpha, beta, gamma = DEFAULT_WEIGHTS
    r = _report(ks_oot=0.40, psi_oot=0.08, gap=0.02)
    expected = alpha * (0.40 - trig) - beta * 0.08 - gamma * 0.02
    assert score(r, trig) == pytest.approx(expected, abs=1e-9)


def test_score_ranking_stability_preferred():
    trig = 0.371
    # 高 KS 但高 PSI 的方案应劣于低 PSI/低 Gap 的稳定方案（稳定性 > 泛化 > 性能）
    unstable = _report(ks_oot=0.45, psi_oot=0.20, gap=0.08)
    stable = _report(ks_oot=0.40, psi_oot=0.05, gap=0.01)
    assert score(stable, trig) > score(unstable, trig)


def test_best_of_n():
    plans = [Plan(action=AgentType.TRAIN_STRATEGIST, config={"strategy": s})
             for s in ("base", "generalization", "high_regularization")]
    scores = [1.0, 3.0, 2.0]
    assert select_best(plans, scores) is plans[1]


def test_score_negative_ranking():
    # 边界：R(τ) 可整体为负（KS 未恢复 + 高 PSI/高 Gap），排序仍应正确
    trig = 0.40
    worse = _report(ks_oot=0.38, psi_oot=0.20, gap=0.10)   # KS 更低、PSI/Gap 更高
    better = _report(ks_oot=0.39, psi_oot=0.06, gap=0.02)  # 相对更优但 KS 仍低于触发点
    s_worse = score(worse, trig)
    s_better = score(better, trig)
    assert s_worse < 0 and s_better < 0
    assert s_better > s_worse


def test_select_best_empty_raises():
    with pytest.raises(ValueError):
        select_best([], [])


def test_select_best_length_mismatch():
    plans = [Plan(action=AgentType.TRAIN_STRATEGIST, config={"strategy": "base"})]
    with pytest.raises(ValueError, match="长度不一致"):
        select_best(plans, [1.0, 2.0])


def test_select_best_none_score():
    plans = [Plan(), Plan()]
    with pytest.raises(ValueError, match="None"):
        select_best(plans, [1.0, None])