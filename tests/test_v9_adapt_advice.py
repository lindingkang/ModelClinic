"""v9：adapt_train 完整实现 + credit 动作建议器（TRD_v9 §10.2）。

测试依赖 ADAPT_TRAIN_ENABLED 开关；默认关闭时桩行为保持（v8 兼容）。
"""
import json

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.acrm.agents.adapt import AdaptAgent, normalize_sub_method
from src.acrm.data.adapt_train import (slice_recent_window, recent_decay_weights,
                                       combine_weights)
from src.acrm.knowledge.rules import validate
from src.acrm.llm import prompts
from src.acrm.orchestrator import Orchestrator
from src.acrm.types import (ScenarioConfig, DriftTrigger, Plan, AgentType,
                            CreditEntry, MetricReport, State, recipe_from_dict,
                            recipe_to_dict)


class _NoLlm:
    def chat(self, messages, **kw):
        raise RuntimeError("no llm")


def _df(n=600, start="2015-01-01"):
    rng = np.random.RandomState(0)
    return pd.DataFrame({
        "issue_d": pd.to_datetime(start) + pd.to_timedelta(np.arange(n), unit="D"),
        "f1": rng.randn(n), "f2": rng.randn(n),
        "y": [0, 1] * (n // 2),
    })


def _ctx(n=600):
    df = _df(n)
    val = df.iloc[:40].copy()
    return {
        "cfg": ScenarioConfig(min_sample_per_segment=1, max_obs_window_days=1460),
        "state": State(ks_oot=0.3, psi_oot=0.05),
        "pool_df": df, "cutoff": "2016-12-31",
        "train_df": df, "oot_df": val, "val_df": val,
        "cohort_spec": {"obs_window": 90},
        "model": None, "feature_cols": ["f1", "f2"],
        "config": {"mode": "adapt_train"},
        "adapt_train_spec": {},
    }, df


# ---------------------------------------------------------------------------
# 纯函数层
# ---------------------------------------------------------------------------
def test_slice_recent_window_days():
    df = _df(600)   # 2015-01-01 起每天一行 → 覆盖 ~600 天
    sliced, meta = slice_recent_window(df, window_days=100)
    assert sliced is not None and 90 <= len(sliced) <= 102   # ~100 天
    assert meta["n_after"] < meta["n_before"]
    assert meta["days_covered"] <= 100


def test_slice_recent_window_frac_and_errors():
    df = _df(200)
    sliced, meta = slice_recent_window(df, window_frac=0.5)
    assert sliced is not None and len(sliced) == 100 and meta["window_frac"] == 0.5
    # days 优先于 frac
    s2, _ = slice_recent_window(df, window_days=30, window_frac=0.9)
    assert len(s2) <= 32
    # 非法输入 → (None, reason)
    assert slice_recent_window(df, window_frac=0)[1]["reason"] == "invalid_frac"
    assert slice_recent_window(df, window_days=0)[1]["reason"] == "invalid_days"
    assert slice_recent_window(pd.DataFrame({"a": [1]}))[1]["reason"]
    assert slice_recent_window(None)[1]["reason"]


def test_recent_decay_weights_and_combine():
    df = _df(100)
    w = recent_decay_weights(df, 90)
    assert w is not None and len(w) == 100 and w[-1] >= w[0]
    assert recent_decay_weights(pd.DataFrame({"a": [1]}), 90) is None
    # combine：相乘归一；None 回退另一侧
    w2 = combine_weights(np.full(100, 2.0), np.full(100, 3.0))
    assert np.isclose(float(np.mean(w2)), 1.0)
    assert np.allclose(combine_weights(None, w), w)
    assert combine_weights(w, None) is not None
    assert combine_weights(np.ones(3), np.ones(5)) is not None   # 长度不符 → 新权重


def test_normalize_sub_method():
    assert normalize_sub_method("WINDOW") == "window"
    assert normalize_sub_method("weight") == "weight"
    assert normalize_sub_method("bogus") in ("window", "weight")


# ---------------------------------------------------------------------------
# AdaptAgent 层（双门控）
# ---------------------------------------------------------------------------
def test_adapt_train_stub_when_disabled(monkeypatch):
    monkeypatch.setattr(settings, "ADAPT_TRAIN_ENABLED", False)
    ctx, df = _ctx()
    out = AdaptAgent(client=_NoLlm()).execute(ctx)
    assert out.diagnostic_flags.get("adapt_train_stub") is True
    assert ctx["train_df"] is df and ctx["adapt_train_spec"] == {}   # 状态未变


def test_adapt_train_window_replaces_train_df(monkeypatch):
    monkeypatch.setattr(settings, "ADAPT_TRAIN_ENABLED", True)
    monkeypatch.setattr(settings, "ADAPT_TRAIN_MIN_SAMPLES", 100)
    ctx, df = _ctx(600)
    out = AdaptAgent(client=_NoLlm()).execute(ctx)
    assert out.diagnostic_flags.get("adapt_train_applied") is True
    assert len(ctx["train_df"]) < len(df)
    assert ctx["adapt_train_spec"]["sub_method"] == "window"
    assert "n_train_after" in out.updated_metrics


def test_adapt_train_window_too_small_degrades(monkeypatch):
    monkeypatch.setattr(settings, "ADAPT_TRAIN_ENABLED", True)
    monkeypatch.setattr(settings, "ADAPT_TRAIN_MIN_SAMPLES", 5000)
    ctx, df = _ctx(600)
    out = AdaptAgent(client=_NoLlm()).execute(ctx)
    assert out.diagnostic_flags.get("adapt_train_applied") is False
    assert ctx["train_df"] is df          # no-op：训练集未被替换


def test_adapt_train_weight_combines(monkeypatch):
    monkeypatch.setattr(settings, "ADAPT_TRAIN_ENABLED", True)
    ctx, df = _ctx()
    ctx["config"] = {"mode": "adapt_train", "sub_method": "weight"}
    ctx["sample_weight"] = np.full(len(df), 2.0)   # 既有权重 → 应相乘
    out = AdaptAgent(client=_NoLlm()).execute(ctx)
    assert out.diagnostic_flags.get("adapt_train_applied") is True
    w = ctx["sample_weight"]
    assert w is not None and len(w) == len(df)
    assert ctx["adapt_train_spec"]["sub_method"] == "weight"
    # 相乘后权重比保留（2*x 与 2*y 的比 = x/y），近期 > 远期
    assert w[-1] >= w[0]


def test_adapt_train_window_resets_stale_weights(monkeypatch):
    monkeypatch.setattr(settings, "ADAPT_TRAIN_ENABLED", True)
    monkeypatch.setattr(settings, "ADAPT_TRAIN_MIN_SAMPLES", 100)
    ctx, df = _ctx(600)
    ctx["sample_weight"] = np.full(len(df), 1.0)   # 与切窗后长度不符 → 应重置
    AdaptAgent(client=_NoLlm()).execute(ctx)
    assert ctx["sample_weight"] is None
    assert ctx["adapt_train_spec"].get("weight_reset") is True


def test_recipe_carries_adapt_train_spec():
    r = recipe_from_dict(recipe_to_dict(
        __import__("src.acrm.types", fromlist=["Recipe"]).Recipe(adapt_train={"sub_method": "window"})))
    assert r.adapt_train == {"sub_method": "window"}
    assert recipe_from_dict({"adapt_train": "bad"}).adapt_train == {}


# ---------------------------------------------------------------------------
# 护栏 + 建议器 + prompt
# ---------------------------------------------------------------------------
def test_rules_adapt_train_window_guard():
    cfg = ScenarioConfig(max_obs_window_days=365)
    ok = Plan(action=AgentType.ADAPT, config={"mode": "adapt_train", "window_days": 200})
    assert validate(ok, {"cfg": cfg}) == []
    bad = Plan(action=AgentType.ADAPT, config={"mode": "adapt_train", "window_days": 400})
    assert any(v.rule.value == "OBS_WINDOW" for v in validate(bad, {"cfg": cfg}))
    bad2 = Plan(action=AgentType.ADAPT, config={"mode": "adapt_train", "window_frac": 2.0})
    assert validate(bad2, {"cfg": cfg})
    bad3 = Plan(action=AgentType.ADAPT, config={"mode": "adapt_train", "window_days": "abc"})
    assert validate(bad3, {"cfg": cfg})          # 非法值 → 违规，不抛


def test_advice_stats_and_recommend():
    sc = ScenarioConfig(use_retrieval=False, use_alignment=False, best_of_n=1)
    o = Orchestrator(scenario=sc, trigger=DriftTrigger(), client=object())
    o.v8_enabled = True
    for d, acc in ((0.004, True), (0.002, True), (-0.01, False)):
        o.credit_log.append(CreditEntry(round=1, action="TrainStrategist", mode="",
                                        params={}, delta_ks_val=d, accepted=acc))
    stats = o._advice_stats()
    assert stats and stats[0]["action"] == "TrainStrategist"
    assert stats[0]["n"] == 3 and stats[0]["accept_rate"] == pytest.approx(2 / 3)
    assert stats[0]["mean_delta"] == pytest.approx((0.004 + 0.002 - 0.01) / 3)
    # 均值为负 → 不推荐（推荐只看 mean_delta > 0）
    assert o._advice_recommend(stats) is None
    # 均值为正 → 推荐
    o.credit_log = [CreditEntry(round=1, action="TrainStrategist", mode="",
                                params={}, delta_ks_val=0.004, accepted=True),
                    CreditEntry(round=2, action="TrainStrategist", mode="",
                                params={}, delta_ks_val=0.002, accepted=False)]
    assert o._advice_recommend(o._advice_stats()) == "TrainStrategist"
    # banned → 不推荐
    o.banned_keys.add(("TrainStrategist", "", "{}"))
    assert o._advice_recommend(o._advice_stats()) is None


def test_advice_text_gates_and_block():
    sc = ScenarioConfig(use_retrieval=False, use_alignment=False, best_of_n=1)
    o = Orchestrator(scenario=sc, trigger=DriftTrigger(), client=object())
    o.v8_enabled = True
    o.credit_log = [CreditEntry(round=1, action="Adapt", mode="reweight",
                                delta_ks_val=0.005, accepted=True),
                    CreditEntry(round=2, action="Adapt", mode="reweight",
                                delta_ks_val=0.003, accepted=True)]
    monkey_free_text = o._advice_text()
    assert "近期动作统计" in monkey_free_text and "Adapt(reweight)" in monkey_free_text
    assert "非强制" in monkey_free_text
    # 三重门控：V8 off / legacy / CREDIT_ADVICE off → 空
    o.v8_enabled = False
    assert o._advice_text() == ""
    o.v8_enabled, o.legacy_actions = True, True
    assert o._advice_text() == ""
    o.legacy_actions = False
    settings.CREDIT_ADVICE_ENABLED = False
    assert o._advice_text() == ""
    settings.CREDIT_ADVICE_ENABLED = True
    # prompts.advice_block 空 stats → ""
    assert prompts.advice_block([], None) == ""


def test_orchestrator_user_accepts_advice_kwarg():
    user = prompts.orchestrator_user(State(ks_oot=0.3), advice_text="【近期动作统计】x")
    assert "【近期动作统计】x" in user
    user2 = prompts.orchestrator_user(State(ks_oot=0.3))
    assert "近期动作统计" not in user2      # 旧调用零改动


def test_adapt_train_schema_prompt():
    sys_txt = prompts.adapt_system("adapt_train")
    assert "sub_method" in sys_txt and "window" in sys_txt
