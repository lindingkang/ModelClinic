"""v8 特征预筛 + 兼容开关（TRD_v8 §12.3 #20、#23-24）。"""
import json
import numpy as np
import pandas as pd

from config import settings
from src.acrm.agents.feature_select import FeatureSelectAgent, prefilter_features
from src.acrm.agents.model_eval import compute_eval_report
from src.acrm.metrics.report import build_dual_report
from src.acrm.orchestrator import Orchestrator
from src.acrm.types import ScenarioConfig, DriftTrigger, State, MetricReport


class _FakeClient:
    def chat(self, messages, **kw):
        return json.dumps({"drop": ["f2"], "add": []})


def _ctx(mode=None, psi_f2=0.6):
    n = 80
    rng = np.random.RandomState(0)
    df = pd.DataFrame({
        "f1": rng.randn(n), "f2": rng.randn(n), "y": [0, 1] * (n // 2),
    })
    val = pd.DataFrame({"f1": rng.randn(n), "f2": rng.randn(n) + psi_f2,
                        "y": [0, 1] * (n // 2)})
    return {
        "cfg": ScenarioConfig(min_sample_per_segment=1, feature_psi_threshold=0.25,
                              iv_weak_threshold=0.0),
        "state": State(ks_oot=0.3, psi_oot=0.05),
        "catalog_features": ["f1", "f2"],
        "feature_cols": ["f1", "f2"], "nominated_features": ["f1", "f2"],
        "train_df": df, "oot_df": val, "val_df": val,
        "shap": {"f1": {"mean_abs": 0.2, "mean_signed": 0.1},
                 "f2": {"mean_abs": 0.1, "mean_signed": -0.1}},
        "biz_req": {"intent": "恢复 KS"},
        "config": {"mode": mode} if mode else {},
    }


def test_prefilter_removes_high_psi_feature():
    ctx = _ctx()
    kept, removed = prefilter_features(["f1", "f2"], ctx["train_df"], ctx["val_df"], 0.25)
    assert kept == ["f1"] and removed[0]["name"] == "f2" and removed[0]["reason"] == "PSI"


def test_feature_select_prefilter_then_llm_delta():
    settings.FEATURE_PREFILTER = True
    ctx = _ctx()
    out = FeatureSelectAgent(client=_FakeClient()).execute(ctx)
    # f2 先被预筛剔除，LLM 再 drop f2（无效）→ 最终只剩 f1
    assert ctx["feature_cols"] == ["f1"]
    assert ctx["prefilter"]["enabled"] is True
    assert "f2" in [r["name"] for r in ctx["prefilter"]["removed"]]
    assert out.diagnostic_flags.get("feature_selected") is True


def test_prefilter_only_mode_no_llm():
    # 旧 FeatureFilter 的 canonical 映射：mode=prefilter → 仅预筛、不调 LLM
    ctx = _ctx("prefilter")
    out = FeatureSelectAgent(client=object()).execute(ctx)   # 无 LLM 客户端也不崩
    assert ctx["feature_cols"] == ["f1"]
    assert out.diagnostic_flags.get("prefilter_only") is True


def test_prefilter_disabled_keeps_features():
    settings.FEATURE_PREFILTER = False
    ctx = _ctx()
    FeatureSelectAgent(client=_FakeClient()).execute(ctx)
    assert set(ctx["feature_cols"]) == {"f1"}    # 仅 LLM drop，无预筛剔除
    settings.FEATURE_PREFILTER = True


def test_eval_report_dual_fields():
    n = 80
    rng = np.random.RandomState(1)
    train = pd.DataFrame({"f1": rng.randn(n), "y": [0, 1] * (n // 2)})
    val = pd.DataFrame({"f1": rng.randn(n), "y": [0, 1] * (n // 2)})
    test = pd.DataFrame({"f1": rng.randn(n), "y": [1, 0] * (n // 2)})
    from src.acrm.models import lgbm
    model, _ = lgbm.train(train, ["f1"], "y", strategy="base", fast=True)
    rep_v = compute_eval_report(model, train, val, ["f1"], eval_name="val")
    assert rep_v.ks_val is not None and rep_v.eval_set == "val"
    assert rep_v.sample_sizes.get("val") == len(val)
    rep_t = compute_eval_report(model, train, test, ["f1"], eval_name="test")
    assert rep_t.ks_test is not None and rep_t.ks_test == rep_t.ks_oot
    assert rep_t.bad_rate_train is not None and rep_t.bad_rate_test is not None


def test_dual_report_with_calibrator():
    rng = np.random.RandomState(2)
    n = 200
    y = np.array([0, 1] * (n // 2))
    tr_s = rng.rand(n)
    va_s = rng.rand(n)
    te_s = rng.rand(n)
    rep = build_dual_report(tr_s, y, va_s, y, te_s, y,
                            sample_sizes={"good": 100, "bad": 100})
    assert rep.ks_val is not None and rep.ks_test is not None
    assert rep.bad_rate_val == 0.5 and rep.ks_test_calibrated is not None


def test_legacy_actions_switch_uses_old_enum():
    from src.acrm.llm import prompts
    assert prompts.action_enum() == ["FeatureSelect", "TrainStrategist", "Adapt", "Terminate"]
    legacy = prompts.action_enum(legacy=True)
    assert "DataSelect" in legacy and "ModelEval" in legacy
    sys_txt = prompts.orchestrator_system(ScenarioConfig(), legacy_actions=True)
    assert "DataSelect" in sys_txt and "Adapt 说明" not in sys_txt
    sys_txt_v8 = prompts.orchestrator_system(ScenarioConfig())
    assert "Adapt 说明" in sys_txt_v8 and "TrainStrategist" in sys_txt_v8


def test_v7_compat_mode_skips_v8(monkeypatch, tmp_path):
    # V8_ENABLED=0：不切 test、finalize 不评 test（v7 行为）
    monkeypatch.setattr(settings, "V8_ENABLED", False)
    monkeypatch.setattr(settings, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(settings, "RETRIEVAL_WARMUP", False)
    monkeypatch.setattr(settings, "MEMORY_INDEX_PATH", tmp_path / "mem.npz")
    n = 120
    rng = np.random.RandomState(3)
    frame = pd.DataFrame({
        "issue_d": pd.to_datetime("2015-01-01") + pd.to_timedelta(np.arange(n) * 3, unit="D"),
        "f1": rng.randn(n), "f2": rng.randn(n), "y": [0, 1] * (n // 2),
    })

    class C:
        def chat_record(self, messages, **kw):
            return {"content": json.dumps({"action": "Terminate"}),
                    "raw_response": {}, "model": "fake", "model_switched": False}

        def chat(self, messages, **kw):
            return "{}"

    sc = ScenarioConfig(scenario_id="v7compat", use_retrieval=False, use_alignment=False,
                        best_of_n=1, min_sample_per_segment=1, target_ks=1.0)
    o = Orchestrator(scenario=sc, trigger=DriftTrigger(ks_base=0.5, ks_trigger=0.4),
                     frame=frame, catalog_features=["f1", "f2"],
                     train_window=("2015-01-01", "2015-08-01"),
                     oot_window=("2015-08-02", "2015-12-31"), client=C())
    traj = o.run()
    assert traj.result is not None
    assert o.context["test_df"] is None          # v7：不切 test
    assert o.test_meta.get("final") is None      # v7：不评 test
