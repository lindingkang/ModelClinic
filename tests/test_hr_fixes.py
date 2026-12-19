"""HR 修复回归（HR-2/3/4/5/6/7/8）。

全部离线：不依赖真实 LLM（用假客户端）、不依赖 GPU。
"""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.acrm.types import (State, Action, Outcome, Step, Trajectory, Plan,
                            AgentType, ScenarioConfig, DriftTrigger, MetricReport,
                            TrajectoryResult, RuleType)
from src.acrm.orchestrator import Orchestrator
from src.acrm.llm import prompts
from src.acrm.llm.client import extract_json
from src.acrm.agents.feature_select import FeatureSelectAgent, ensure_min_features
from src.acrm.agents.data_select import DataSelectAgent
from src.acrm.models import lgbm
from src.acrm.memory.index import MultiViewEmbedder, MemoryIndex
from src.acrm.knowledge.retrieval import RetrievalStream
from src.acrm.memory.trajectory import save_trajectory


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------
class _FakeClient:
    """按 system prompt 区分「编排器 / 各专家」并返回对应 JSON。"""

    def __init__(self, plans=None):
        self.plans = list(plans or [])
        self.orch_temps = []

    def chat_record(self, messages, **kw):
        self.orch_temps.append(kw.get("temperature"))
        plan = self.plans.pop(0) if self.plans else {"action": "Terminate"}
        return {"content": json.dumps(plan, ensure_ascii=False),
                "raw_response": {}, "model": "fake", "model_switched": False}

    def chat(self, messages, **kw):
        sys_txt = " ".join(m.get("content", "") for m in messages
                           if m.get("role") == "system")
        if "Train Strategist" in sys_txt:
            return json.dumps({"strategy": "high_regularization"})
        if "Data Select" in sys_txt:
            return json.dumps({"obs_window": 300, "perf_window": None,
                               "cohort_filter": None})
        if "Feature Select" in sys_txt:
            return json.dumps({"drop": ["f2"], "add": []})
        return "ok"


def _frame(n=120):
    rng = np.random.RandomState(0)
    issue = pd.to_datetime("2015-01-01") + pd.to_timedelta(np.arange(n) * 3, unit="D")
    return pd.DataFrame({
        "issue_d": issue,
        "f1": rng.randn(n), "f2": rng.randn(n),
        "y": [0, 1] * (n // 2),
    })


# ---------------------------------------------------------------------------
# HR-8：收敛严格对齐论文（TargetMet = OOT KS ≥ 场景目标，不用 gap）
# ---------------------------------------------------------------------------
def test_hr8_target_met_uses_target_ks_not_gap():
    orch = Orchestrator(scenario=ScenarioConfig(target_ks=0.40),
                        trigger=DriftTrigger(ks_base=0.6, ks_trigger=0.3, delta=0.3),
                        client=_FakeClient())
    hit = State(ks_oot=0.41, gap=0.99)     # gap 很大也不影响
    miss = State(ks_oot=0.39, gap=0.0)
    assert orch.target_met(hit) is True
    assert orch.target_met(miss) is False


def test_hr8_target_ks_defaults_to_event_baseline():
    # 无 scenario.target_ks 时回退到「事件口径」原始触发点 ks_base，而非重校准值
    orch = Orchestrator(scenario=ScenarioConfig(), trigger=DriftTrigger(
        ks_base=0.39, ks_trigger=0.30, delta=0.09), client=_FakeClient())
    orch._baseline_trigger = DriftTrigger(ks_base=0.39, ks_trigger=0.30, delta=0.09)
    orch.trigger = DriftTrigger(ks_base=0.78, ks_trigger=0.31, delta=0.47)  # 模拟重校准
    assert orch.target_met(State(ks_oot=0.40)) is True
    assert orch.target_met(State(ks_oot=0.35)) is False


def test_hr8_guardrails_include_model_psi():
    orch = Orchestrator(scenario=ScenarioConfig(psi_threshold=0.10,
                                                min_sample_per_segment=1),
                        trigger=DriftTrigger(), client=_FakeClient())
    orch.context = {"report": MetricReport(sample_sizes={"good": 500, "bad": 500})}
    assert orch.check_guardrails(State(psi_oot=0.05)) is True
    assert orch.check_guardrails(State(psi_oot=0.12)) is False


# ---------------------------------------------------------------------------
# HR-5：best-of-N 候选生成需 temperature>0
# ---------------------------------------------------------------------------
def test_hr5_candidate_temperature():
    st = State(scenario_id="s", ks_train=0.5, ks_oot=0.3, psi_oot=0.05, gap=0.2)
    payload = {"action": "Terminate", "intent": "done"}

    c_on = _FakeClient([payload])
    orch = Orchestrator(scenario=ScenarioConfig(use_retrieval=False,
                                                use_alignment=True, best_of_n=3),
                        trigger=DriftTrigger(ks_base=0.5, ks_trigger=0.3, delta=0.2),
                        client=c_on)
    plan, _ = orch._generate_plan(st, None)
    assert c_on.orch_temps[-1] == settings.LLM_CANDIDATE_TEMPERATURE
    assert plan.intent == "done"

    c_off = _FakeClient([payload])
    orch2 = Orchestrator(scenario=ScenarioConfig(use_retrieval=False,
                                                 use_alignment=True, best_of_n=1),
                         trigger=DriftTrigger(ks_base=0.5, ks_trigger=0.3, delta=0.2),
                         client=c_off)
    orch2._generate_plan(st, None)
    assert c_off.orch_temps[-1] == 0.0


# ---------------------------------------------------------------------------
# HR-2：Orchestrator 只出 intent；专家自决产物
# ---------------------------------------------------------------------------
def test_hr2_plan_carries_intent_not_artifact():
    orch = Orchestrator(scenario=ScenarioConfig(), trigger=DriftTrigger(),
                        client=_FakeClient())
    plan = orch._plan_from_dict({"action": "TrainStrategist",
                                 "intent": "抗过拟合压低 Gap"})
    assert plan.action is AgentType.TRAIN_STRATEGIST
    assert plan.intent == "抗过拟合压低 Gap"
    assert plan.config == {}


def test_hr2_specialist_decides_artifact_from_typed_input():
    ctx = {
        "cfg": ScenarioConfig(),
        "state": State(ks_oot=0.3, psi_oot=0.05),
        "catalog_features": ["f1", "f2"],
        "feature_cols": ["f1", "f2"],
        "nominated_features": ["f1", "f2"],
        "config": {},   # orchestrator 未给产物
        "biz_req": {"intent": "恢复 KS", "goal": "稳定优先", "constraints": "禁泄露"},
    }
    out = FeatureSelectAgent(client=_FakeClient()).execute(ctx)
    feats = ctx["nominated_features"]
    assert "f1" in feats                          # 专家自行提名（含 LLM 返回）
    assert len(feats) >= 1                        # 小 catalog 无法凑满 min，但不会丢提名
    assert ctx["feature_cols"] == feats
    assert out.diagnostic_flags.get("feature_selected") is True


def test_hr2_full_run_specialist_strategy_not_from_orchestrator(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(settings, "RETRIEVAL_WARMUP", False)
    monkeypatch.setattr(settings, "MEMORY_INDEX_PATH", tmp_path / "mem.npz")

    fake = _FakeClient([
        {"action": "TrainStrategist", "intent": "抗过拟合压低 Gap"},
        {"action": "Terminate"},
    ])
    scenario = ScenarioConfig(
        scenario_id="unit_e2e", use_retrieval=False, use_alignment=False,
        best_of_n=1, min_sample_per_segment=1, psi_threshold=0.10,
        feature_psi_threshold=0.20, max_obs_window_days=1460,
        target_ks=1.0, tmax=2,
    )
    orch = Orchestrator(
        scenario=scenario,
        trigger=DriftTrigger(ks_base=0.4, ks_trigger=0.3, delta=0.1),
        frame=_frame(), catalog_features=["f1", "f2"],
        train_window=("2015-01-01", "2015-08-01"),
        oot_window=("2015-08-02", "2015-12-31"),
        client=fake,
    )
    traj = orch.run()

    assert len(traj.steps) == 1
    st = traj.steps[0]
    assert st.action.agent is AgentType.TRAIN_STRATEGIST
    assert st.action.intent == "抗过拟合压低 Gap"
    assert st.action.config == {}          # 编排器未下发 strategy 产物
    attempts = orch.context.get("train_attempts") or []
    assert attempts and attempts[-1]["strategy"] == "high_regularization"
    assert traj.result in (TrajectoryResult.HUMAN_HANDOVER, TrajectoryResult.TMAX_EXCEEDED)


# ---------------------------------------------------------------------------
# HR-3：typed input 对齐 Table 1
# ---------------------------------------------------------------------------
def test_hr3_typed_prompts():
    s = State(ks_train=0.5, ks_oot=0.3, psi_oot=0.05, gap=0.2)
    ds = prompts.data_select_user(
        s, {"ks_base": 0.5, "ks_trigger": 0.3, "delta": 0.2, "target_ks": 0.39,
            "drifting_features": [{"name": "fico_range_low", "psi": 0.15}]},
        {"protected_segments": ["grade_A"], "max_obs_window_days": 1460})
    assert "业务硬约束" in ds and "受保护客群" in ds and "fico_range_low" in ds

    fs = prompts.feature_select_user(
        s, ["fico_range_low", "int_rate"],
        {"intent": "恢复 KS", "goal": "稳定优先", "constraints": "禁泄露"})
    assert "业务要求" in fs and "FICO" in fs

    ts = prompts.train_strategist_user(
        s, "fb", [{"strategy": "base", "ks_train": 0.5, "ks_oot": 0.3,
                   "gap": 0.2, "psi_oot": 0.05}],
        {"good": 100, "bad": 100}, 20)
    assert "历次训练策略" in ts and "样本量" in ts

    ex = prompts.explanation_user(
        MetricReport(ks_train=0.5, ks_oot=0.3, psi_oot=0.05, gap=0.2),
        {"fico_range_low": {"mean_abs": 0.1, "mean_signed": 0.02}})
    assert "SHAP" in ex


def test_hr3_shap_contributions():
    df = _frame(80)
    model, _ = lgbm.train(df, ["f1", "f2"], "y", strategy="base", fast=True)
    shap = lgbm.shap_contributions(model, df, ["f1", "f2"])
    assert shap and all("mean_abs" in v for v in shap.values())


# ---------------------------------------------------------------------------
# HR-4 / HR-7：完整 SAO 历史 + 检索暖机 + tmax
# ---------------------------------------------------------------------------
def test_hr4_history_text_full_sao():
    orch = Orchestrator(scenario=ScenarioConfig(), trigger=DriftTrigger(),
                        client=_FakeClient())
    s1 = State(ks_train=0.5, ks_oot=0.3, psi_oot=0.05, gap=0.2,
               cohort_size=100, feature_count=10)
    step = Step(
        round=1, state=s1,
        action=Action(agent=AgentType.TRAIN_STRATEGIST, intent="抗过拟合"),
        outcome=Outcome(detail="trained",
                        updated_metrics={"ks_train": 0.5, "ks_oot": 0.31,
                                         "psi_oot": 0.04, "gap": 0.19}),
    )
    orch.traj = Trajectory(scenario_id="x", steps=[step],
                           result=TrajectoryResult.CONVERGED)
    txt = orch._history_text()
    assert "a(t): TrainStrategist" in txt
    assert "intent=抗过拟合" in txt
    assert "执行后" in txt and "KS_oot=0.310" in txt


def test_hr4_retrieval_warmup(tmp_path):
    sid = tmp_path / "unit"
    sid.mkdir(parents=True)
    traj = Trajectory(
        scenario_id="unit",
        trigger=DriftTrigger(ks_base=0.4, ks_trigger=0.3, delta=0.1, psi_trigger=0.06),
        steps=[Step(round=1,
                    state=State(ks_train=0.4, ks_oot=0.3, psi_oot=0.06, gap=0.1,
                                cohort_size=1000, feature_count=50,
                                flags={"psi_features": {"fico_range_low": 0.15}}),
                    action=Action(agent=AgentType.DATA_SELECT),
                    outcome=Outcome(detail="ok"))],
        result=TrajectoryResult.CONVERGED,
    )
    save_trajectory(traj, sid / "trajectory_1.json")

    rs = RetrievalStream()
    added = rs.warmup_from_logs(tmp_path)
    assert added == 1 and len(rs) == 1

    q = State(scenario_id="unit", ks_train=0.4, ks_oot=0.3, psi_oot=0.06, gap=0.1,
              cohort_size=1000, feature_count=50,
              flags={"ks_delta": 0.1, "ks_base": 0.4,
                     "psi_features": {"fico_range_low": 0.15}})
    hits = rs.retrieve(q)
    assert hits and "[SCENARIO] unit" in hits[0]["text"]


def test_hr7_default_tmax_at_least_6(monkeypatch):
    from experiments import run_refresh, run_ablation
    monkeypatch.setattr(sys, "argv", ["prog"])
    assert run_refresh.parse_args().tmax >= 6
    assert run_ablation.parse_args().tmax >= 6


# ---------------------------------------------------------------------------
# HR-6：多视图编码 + 晚期融合（不使用 scenario_id，避免标签泄漏）
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 长跑前的稳定性修复：FeatureSelect 防欠拟合 / DataSelect 最小样本护栏 / 禁止提前终止
# ---------------------------------------------------------------------------
def test_feature_select_min_features_guard():
    catalog = ["a", "b", "c", "d", "e", "total_pymnt"]
    out = ensure_min_features(["a"], ["a", "b"], catalog, 4)
    assert len(out) >= 4
    assert out[:2] == ["a", "b"]          # 保留上一个可用特征集
    assert "total_pymnt" not in out       # 泄露列剔除


def test_data_select_rejects_too_small_cohort():
    n = 100
    df = pd.DataFrame({
        "issue_d": pd.to_datetime("2015-01-01") + pd.to_timedelta(np.arange(n), unit="D"),
        "annual_inc": np.arange(n, dtype=float),
        "y": [0, 1] * (n // 2),
    })
    cfg = ScenarioConfig(max_obs_window_days=1460, min_sample_per_segment=30)
    ctx = {
        "cfg": cfg, "state": None, "pool_df": df, "cutoff": "2015-04-20",
        "train_df": df,
        "cohort_spec": {"obs_window": 1460, "perf_window": None, "cohort_filter": None},
        "config": {"obs_window": 1460,
                   "cohort_filter": {"op": "lt", "field": "annual_inc", "value": 5}},
    }
    DataSelectAgent().execute(ctx)          # 新 cohort 仅 5 行 → 应被拒
    assert len(ctx["train_df"]) == n        # 保留原训练集，未被砍废


def test_continue_on_unmet_terminate():
    class C:
        def __init__(self):
            self.n = 0

        def chat_record(self, messages, **kw):
            self.n += 1
            return {"content": json.dumps({"action": "Terminate", "intent": "done"}),
                    "raw_response": {}, "model": "fake", "model_switched": False}

        def chat(self, messages, **kw):
            return "{}"

    def _orch(flag):
        sc = ScenarioConfig(target_ks=1.0, continue_on_unmet_terminate=flag,
                            use_retrieval=False, use_alignment=False, best_of_n=1,
                            psi_threshold=0.10, min_sample_per_segment=1)
        o = Orchestrator(scenario=sc,
                         trigger=DriftTrigger(ks_base=0.4, ks_trigger=0.3, delta=0.1),
                         client=C())
        o.context = {"report": MetricReport(sample_sizes={"good": 500, "bad": 500}),
                     "psi_features": {}, "current_features": []}
        return o

    o_on = _orch(True)
    plan = o_on._produce_plan(State(ks_oot=0.3, psi_oot=0.05))
    assert plan.action is AgentType.TERMINATE
    assert o_on.client.n >= 2               # 未达标时重提示继续

    o_off = _orch(False)
    o_off._produce_plan(State(ks_oot=0.3, psi_oot=0.05))
    assert o_off.client.n == 1              # 默认不干预，允许转人工


def test_hr6_multiview_no_scenario_leak_and_late_fusion():
    emb = MultiViewEmbedder()
    base = dict(ks_train=0.4, ks_oot=0.3, psi_oot=0.05, gap=0.1,
                flags={"ks_delta": 0.1, "ks_base": 0.4,
                       "psi_features": {"fico_range_low": 0.15}})
    va = emb.encode(State(scenario_id="structural_1", **base))
    vb = emb.encode(State(scenario_id="behavioral_2", **base))
    assert set(va) == {"global", "feature", "segment"}
    for k in va:
        assert np.allclose(va[k], vb[k], atol=1e-9)   # 与 scenario_id 无关

    idx = MemoryIndex()
    idx.add(va, {"traj_id": "a"})
    idx.add(vb, {"traj_id": "b"})
    hits = idx.search(va, k=2)
    assert hits[0][0] in ("a", "b")
    assert hits[0][1] >= hits[1][1]


# ---------------------------------------------------------------------------
# FeatureSelect 增量语义（drop/add）+ 当前特征 SHAP + FeatureFilter 放松
# ---------------------------------------------------------------------------
def test_feature_select_delta_drop_add():
    from src.acrm.agents.feature_select import parse_feature_delta
    new, delta = parse_feature_delta(
        {"drop": ["a", "x"], "add": ["d", "a"]},
        current=["a", "b", "c"], catalog=["a", "b", "c", "d", "total_pymnt"])
    assert delta["drop"] == ["a"]           # x 不在 current → 忽略
    assert delta["add"] == ["d"]            # a 已在 current、total_pymnt 泄露 → 忽略
    assert new == ["b", "c", "d"]


def test_feature_select_delta_no_full_passthrough():
    # 关键：只 drop 2 个就应真的少 2 个，而不是把整个 catalog 并回来
    from src.acrm.agents.feature_select import parse_feature_delta
    catalog = [f"f{i}" for i in range(100)]
    new, delta = parse_feature_delta(
        {"drop": ["f0", "f1"], "add": []}, list(catalog), catalog)
    assert len(new) == 98
    assert "f0" not in new and "f1" not in new


def test_feature_select_prompt_includes_shap_and_used_mark():
    s = State(ks_oot=0.3, psi_oot=0.05)
    txt = prompts.feature_select_user(
        s, ["fico_range_low", "int_rate"], {"intent": "恢复 KS"},
        current_features=["fico_range_low"],
        shap={"fico_range_low": {"mean_abs": 0.12, "mean_signed": -0.03}})
    assert "mean|SHAP|=0.1200" in txt
    assert "SHAP 总和" in txt
    assert "[使用中] fico_range_low" in txt
    assert "int_rate" in txt


def test_shap_contributions_all_features():
    df = _frame(80)
    model, _ = lgbm.train(df, ["f1", "f2"], "y", strategy="base", fast=True)
    shap = lgbm.shap_contributions(model, df, ["f1", "f2"], max_features=None)
    assert set(shap) == {"f1", "f2"}


def test_llm_fallback_disabled_by_default(monkeypatch):
    from src.acrm.llm import client as client_mod
    monkeypatch.setattr(settings, "LLM_ALLOW_FALLBACK", False)
    c = client_mod.LlmClient(base_url="http://x", api_key="k", model="GLM",
                             ds_base_url="http://y", ds_api_key="d", ds_model="DS")
    calls = []

    def boom(base, key, mdl, *a, **k):
        calls.append(mdl)
        raise client_mod._QuotaError("quota")

    monkeypatch.setattr(c, "_post", boom)
    with pytest.raises(Exception):
        c.chat_record([{"role": "user", "content": "x"}])
    assert calls == ["GLM"]                 # 未切 DeepSeek
