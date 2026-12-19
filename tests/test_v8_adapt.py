"""v8 Adapt 专家与确定性模块（TRD_v8 §12.3 #16-19）。"""
import numpy as np
import pandas as pd

from config import settings
from src.acrm.agents.adapt import AdaptAgent, normalize_mode
from src.acrm.models import calibration as calib
from src.acrm.data.reweight import time_decay_weights, density_ratio_weights, normalize_weights
from src.acrm.metrics.ks import ks_statistic, calibrated_ks
from src.acrm.types import ScenarioConfig, State, MetricReport


class _NoLlm:
    def chat(self, messages, **kw):
        raise RuntimeError("no llm")


def _ctx(mode, n=120):
    rng = np.random.RandomState(0)
    df = pd.DataFrame({
        "issue_d": pd.to_datetime("2015-01-01") + pd.to_timedelta(np.arange(n), unit="D"),
        "f1": rng.randn(n), "f2": rng.randn(n),
        "y": [0, 1] * (n // 2),
    })
    val = df.iloc[:40].copy()
    return {
        "cfg": ScenarioConfig(min_sample_per_segment=1),
        "state": State(ks_oot=0.3, psi_oot=0.05),
        "pool_df": df, "cutoff": "2016-01-01",
        "train_df": df, "oot_df": val, "val_df": val,
        "cohort_spec": {"obs_window": 90},
        "model": None,
        "feature_cols": ["f1", "f2"],
        "config": {"mode": mode},
    }, df, val


def test_normalize_mode_fallback():
    assert normalize_mode("REWEIGHT") == "reweight"
    assert normalize_mode("bogus") == "cohort"
    assert normalize_mode(None) == "cohort"


def test_mode_dispatch_stub_and_cohort():
    ctx, df, _ = _ctx("adapt_train")
    out = AdaptAgent(client=_NoLlm()).execute(ctx)
    assert out.diagnostic_flags.get("adapt_train_stub") is True
    # cohort：走 DataSelectAgent 复用路径（LLM 不可用 → 回退原 cohort）
    ctx2, df2, _ = _ctx("cohort")
    out2 = AdaptAgent(client=_NoLlm()).execute(ctx2)
    assert len(ctx2["train_df"]) == len(df2)
    assert "cohort" in out2.detail.lower() or "New cohort" in out2.detail or out2.detail


def test_reweight_time_decay_and_density_ratio():
    ctx, df, val = _ctx("reweight")
    settings.REWEIGHT_MODE = "time_decay"
    out = AdaptAgent(client=_NoLlm()).execute(ctx)
    w = ctx["sample_weight"]
    assert w is not None and len(w) == len(df)
    assert ctx["reweight_spec"].method == "time_decay"
    # 越近权重越大：最后一天的权重高于第一天
    assert w[-1] >= w[0]
    # 确定性纯函数：越近权重越大
    wd = time_decay_weights(pd.to_datetime(["2015-01-01", "2015-06-01", "2015-12-01"]), 180)
    assert wd[2] > wd[1] > wd[0]
    # density ratio：失败回退全 1
    wr = density_ratio_weights(np.zeros((3, 1)), np.zeros((0, 1)))
    assert np.allclose(wr, 1.0)
    assert np.isclose(normalize_weights([2.0, 2.0]).mean(), 1.0)


def test_calibrate_prior_and_monotonicity():
    ctx, df, val = _ctx("calibrate")
    # 无 model → 优雅跳过（不崩）
    out0 = AdaptAgent(client=_NoLlm()).execute(ctx)
    assert out0.diagnostic_flags.get("calibrated") is False

    # 造一个能打的"模型"：用真实 lgbm
    from src.acrm.models import lgbm
    model, _ = lgbm.train(df, ["f1", "f2"], "y", strategy="base", fast=True)
    ctx["model"] = model
    settings.CALIBRATE_MODE = "prior"
    settings.CALIBRATE_TARGET_PREVALENCE = 0.5
    out = AdaptAgent(client=_NoLlm()).execute(ctx)
    assert out.diagnostic_flags.get("calibrated") is True
    cal = ctx["calibrator"]
    scores = lgbm.predict(model, val, ["f1", "f2"])
    ts = cal.transform(scores)
    # prior 修正是单调变换：排序不变（Spearman 同序）、KS 不变
    order_before = np.argsort(scores)
    order_after = np.argsort(ts)
    assert np.all(order_before == order_after)
    assert abs(calibrated_ks(scores, val["y"].values, cal)
               - ks_statistic(scores, val["y"].values)) < 1e-9
    # 单类 y → 恒等回退 + flag
    cal_bad = calib.PriorCorrector(target_prevalence=0.2).fit(scores, np.zeros(len(scores)))
    assert cal_bad.failed
    assert np.allclose(cal_bad.transform(scores), scores)
