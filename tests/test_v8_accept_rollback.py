"""v8 接受/回滚与 patience（TRD_v8 §12.3 #7-11）。"""
import numpy as np
import pandas as pd

from config import settings
from src.acrm.orchestrator import Orchestrator
from src.acrm.types import (ScenarioConfig, DriftTrigger, Plan, AgentType,
                            MetricReport, State)


def _orch(accept_delta=0.002):
    n = 60
    rng = np.random.RandomState(0)
    train = pd.DataFrame({"f1": rng.randn(n), "f2": rng.randn(n), "y": [0, 1] * (n // 2)})
    oot = pd.DataFrame({"f1": rng.randn(n), "f2": rng.randn(n), "y": [0, 1] * (n // 2)})
    sc = ScenarioConfig(scenario_id="v8acc", use_retrieval=False, use_alignment=False,
                        best_of_n=1, min_sample_per_segment=1)
    o = Orchestrator(scenario=sc, trigger=DriftTrigger(ks_base=0.5, ks_trigger=0.4),
                     frame=None, catalog_features=["f1", "f2"])
    o.context = {
        "cfg": sc, "state": State(round=0), "trigger": o.trigger,
        "frame": None, "pool_df": train, "cutoff": None,
        "train_df": train, "oot_df": oot, "val_df": oot, "test_df": None,
        "valid_df": None, "catalog_features": ["f1", "f2"],
        "feature_cols": ["f1", "f2"], "nominated_features": ["f1", "f2"],
        "model": None, "strategy": "base",
        "report": MetricReport(ks_train=0.5, ks_oot=0.4, psi_oot=0.02, gap=0.1,
                               ks_val=0.4, sample_sizes={"good": 30, "bad": 30}),
        "cohort_spec": {"obs_window": 90}, "psi_features": {}, "iv_features": {},
        "feedback": "", "train_attempts": [], "shap": {},
        "reweight_spec": None, "calibration_spec": None, "calibrator": None,
        "sample_weight": None, "prefilter": {}, "adapt_mode": "",
    }
    o.v8_enabled = True
    o.best_snapshot = o._snapshot()
    settings.ACCEPT_DELTA = accept_delta
    return o


def test_accept_updates_snapshot():
    o = _orch()
    old_snap = o.best_snapshot
    o.context["report"] = MetricReport(ks_train=0.5, ks_oot=0.45, psi_oot=0.02,
                                       gap=0.05, ks_val=0.45,
                                       sample_sizes={"good": 30, "bad": 30})
    accepted, delta = o._accept_or_rollback(
        Plan(action=AgentType.TRAIN_STRATEGIST), 0.40)
    assert accepted is True and delta > 0.002
    assert o.best_snapshot is not old_snap          # 快照被替换
    assert o.rounds_since_best == 0 and o.rollback_count == 0


def test_rollback_restores_full_recipe():
    o = _orch()
    snap = o._snapshot()
    # 动作"恶化"指标 + 改了特征集/策略/模型/report → 应整单回滚
    o.context["feature_cols"] = ["f1"]
    o.context["strategy"] = "more_capacity"
    o.context["report"] = MetricReport(ks_train=0.6, ks_oot=0.35, psi_oot=0.02,
                                       gap=0.25, ks_val=0.35,
                                       sample_sizes={"good": 30, "bad": 30})
    o.context["model"] = object()
    accepted, delta = o._accept_or_rollback(
        Plan(action=AgentType.FEATURE_SELECT), 0.40)
    assert accepted is False and o.rollback_count == 1
    assert o.rounds_since_best == 1
    # INV-4：回滚后逐字段等于快照
    for k in o._SNAPSHOT_FIELDS:
        assert o.context.get(k) is snap.get(k), f"字段 {k} 未恢复"
    assert o.context["feature_cols"] == ["f1", "f2"]


def test_rollback_on_guardrail_fail():
    o = _orch()
    # Δ 足够大但护栏不过（模型 PSI 超阈）→ 仍回滚
    o.context["report"] = MetricReport(ks_train=0.5, ks_oot=0.48, psi_oot=0.5,
                                       gap=0.02, ks_val=0.48,
                                       sample_sizes={"good": 30, "bad": 30})
    cand = o.update_state(State(round=0, ks_train=0.5, ks_oot=0.4, psi_oot=0.02, gap=0.1),
                          None)
    o.scenario.psi_threshold = 0.10
    cand.flags["guardrails_ok"] = False
    accepted, _ = o._accept_or_rollback(Plan(action=AgentType.ADAPT), 0.40, cand)
    assert accepted is False and o.rollback_count == 1


def test_patience_stops_after_k_rounds():
    o = _orch()
    settings.PATIENCE = 2
    o.rounds_since_best = 0
    # 模拟连续 2 轮无新 best
    for _ in range(2):
        o.context["report"] = MetricReport(ks_train=0.5, ks_oot=0.38, psi_oot=0.02,
                                           gap=0.12, ks_val=0.38,
                                           sample_sizes={"good": 30, "bad": 30})
        accepted, _ = o._accept_or_rollback(Plan(action=AgentType.TRAIN_STRATEGIST), 0.40)
        assert accepted is False
    assert o.rounds_since_best >= settings.PATIENCE
    assert o.stall_counts  # 空转计数被记录


def test_patience_reset_on_new_best():
    o = _orch()
    o.rounds_since_best = 3
    o.context["report"] = MetricReport(ks_train=0.5, ks_oot=0.47, psi_oot=0.02,
                                       gap=0.03, ks_val=0.47,
                                       sample_sizes={"good": 30, "bad": 30})
    accepted, _ = o._accept_or_rollback(Plan(action=AgentType.TRAIN_STRATEGIST), 0.40)
    assert accepted is True and o.rounds_since_best == 0
