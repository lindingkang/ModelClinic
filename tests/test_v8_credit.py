"""v8 信用分配与空转抑制（TRD_v8 §12.3 #12-15）。"""
import numpy as np
import pandas as pd

from config import settings
from src.acrm.orchestrator import Orchestrator
from src.acrm.llm import prompts
from src.acrm.types import (ScenarioConfig, DriftTrigger, Plan, AgentType,
                            CreditEntry, MetricReport, State)


def test_credit_entry_fields_and_block():
    e = CreditEntry(round=3, action="Adapt", mode="reweight", params={"method": "time_decay"},
                    ks_val_before=0.3, ks_val_after=0.34, delta_ks_val=0.04,
                    accepted=True, rolled_back=False, guardrails_ok=True,
                    model_used="fake", eval_set="val")
    assert e.eval_set == "val"
    block = prompts.credit_block([e])
    assert "r3 Adapt,reweight" in block and "Δks_val=+0.0400" in block
    assert prompts.credit_block([]) == ""


def test_credit_injected_into_orchestrator_prompt():
    sc = ScenarioConfig(use_retrieval=False, use_alignment=False, best_of_n=1)
    o = Orchestrator(scenario=sc, trigger=DriftTrigger(), client=object())
    o.v8_enabled = True
    o.credit_log = [CreditEntry(round=1, action="TrainStrategist", mode="",
                                delta_ks_val=-0.005, accepted=False, rolled_back=True)]
    user = prompts.orchestrator_user(State(ks_oot=0.3, psi_oot=0.05),
                                     credit_text=o._credit_text())
    assert "近期信用分配" in user and "TrainStrategist" in user
    # v8 关闭 → 不注入
    o.v8_enabled = False
    assert o._credit_text() == ""


def _orch():
    sc = ScenarioConfig(scenario_id="v8credit", use_retrieval=False, use_alignment=False,
                        best_of_n=1, min_sample_per_segment=1)
    o = Orchestrator(scenario=sc, trigger=DriftTrigger(), client=object())
    o.v8_enabled = True
    return o


def test_repeat_negative_banned():
    o = _orch()
    settings.CREDIT_NEG_THRESHOLD = 2
    settings.CREDIT_NEG_WINDOW = 5
    plan = Plan(action=AgentType.TRAIN_STRATEGIST, config={"strategy": "base"})
    for _ in range(2):
        o._record_credit(CreditEntry(round=1, action="TrainStrategist", mode="",
                                     params={"strategy": "base"},
                                     delta_ks_val=-0.01, accepted=False))
    key = o._credit_key(plan)
    assert key in o.banned_keys
    _, reason = o._apply_stall_suppression(plan)
    assert reason == "repeat_negative"


def test_stall_suppression_after_consecutive_noops():
    o = _orch()
    settings.STALL_PATIENCE = 2
    plan = Plan(action=AgentType.ADAPT, config={"mode": "calibrate", "method": "prior"})
    for delta in (0.0, 0.0):
        o.stall_counts[o._credit_key(plan)] = o.stall_counts.get(o._credit_key(plan), 0) + 1
    _, reason = o._apply_stall_suppression(plan)
    assert reason == "stalled"
    # 兜底计划确定性且可执行
    fb = o._fallback_plan(plan, "stalled")
    assert fb.action in (AgentType.ADAPT, AgentType.TRAIN_STRATEGIST, AgentType.FEATURE_SELECT)


def test_canonicalize_legacy_plan():
    o = _orch()
    p = o._canonicalize_plan(Plan(action=AgentType.DATA_SELECT, config={"obs_window": 60}))
    assert p.action is AgentType.ADAPT and p.config["mode"] == "cohort"
    assert p.config["obs_window"] == 60          # 平铺 config，规则校验继续生效
    p2 = o._canonicalize_plan(Plan(action=AgentType.FEATURE_FILTER, config={}))
    assert p2.action is AgentType.FEATURE_SELECT and p2.config["mode"] == "prefilter"
    # legacy 开关不 canonical 化
    o.legacy_actions = True
    p3 = o._canonicalize_plan(Plan(action=AgentType.DATA_SELECT, config={}))
    assert p3.action is AgentType.DATA_SELECT
