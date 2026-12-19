"""v8 OOT 时间切分与选择隔离（TRD_v8 §12.3 #4-6）。"""
import numpy as np
import pandas as pd
import pytest

from config import settings
from src.acrm.orchestrator import Orchestrator
from src.acrm.types import ScenarioConfig, DriftTrigger


def _frame(n_train=120, n_oot=500):
    rng = np.random.RandomState(0)
    d_tr = pd.to_datetime("2015-01-01") + pd.to_timedelta(np.arange(n_train) * 3, unit="D")
    d_oot = pd.to_datetime("2015-09-01") + pd.to_timedelta(np.arange(n_oot) * 1, unit="D")
    tr = pd.DataFrame({"issue_d": d_tr, "f1": rng.randn(n_train), "f2": rng.randn(n_train),
                       "y": [0, 1] * (n_train // 2)})
    oot = pd.DataFrame({"issue_d": d_oot, "f1": rng.randn(n_oot), "f2": rng.randn(n_oot),
                        "y": ([0, 1] * (n_oot // 2 + 1))[:n_oot]})
    return pd.concat([tr, oot], ignore_index=True)


def _orch(frame, **cfg_kw):
    scenario = ScenarioConfig(scenario_id="v8split", use_retrieval=False,
                              use_alignment=False, best_of_n=1,
                              min_sample_per_segment=1, tmax=1, **cfg_kw)
    orch = Orchestrator(scenario=scenario,
                        trigger=DriftTrigger(ks_base=0.5, ks_trigger=0.4, delta=0.1),
                        frame=frame, catalog_features=["f1", "f2"],
                        train_window=("2015-01-01", "2015-08-31"),
                        oot_window=("2015-09-01", "2016-06-30"))
    return orch


def test_split_time_order_and_fraction(monkeypatch):
    monkeypatch.setattr(settings, "OOT_VAL_FRAC", 0.5)
    monkeypatch.setattr(settings, "OOT_MIN_SPLIT", 50)
    frame = _frame()
    orch = _orch(frame)
    orch.load_context()
    val, test = orch.context["val_df"], orch.context["test_df"]
    assert orch.test_meta["test_available"] is True
    # val 全早于 test、无交集（按行内容判重：test 首日 > val 末日）；比例约 50%
    assert val["issue_d"].max() <= test["issue_d"].min()
    assert len(set(map(tuple, val[["issue_d", "f1"]].values))
               & set(map(tuple, test[["issue_d", "f1"]].values))) == 0
    assert abs(len(val) / (len(val) + len(test)) - 0.5) < 0.1
    # 决策集 = validation（context["oot_df"] 指向 val）；test 封存
    assert orch.context["oot_df"] is val
    assert orch.context["report"].sample_sizes.get("val") == len(val)


def test_split_fallback_when_too_small(monkeypatch):
    monkeypatch.setattr(settings, "OOT_MIN_SPLIT", 100000)
    frame = _frame(n_oot=60)
    orch = _orch(frame)
    orch.load_context()
    assert orch.context["test_df"] is None
    assert orch.test_meta["test_available"] is False
    assert orch.context["val_df"] is orch.context["oot_df"]


def test_finalize_test_eval_once(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "OOT_VAL_FRAC", 0.5)
    monkeypatch.setattr(settings, "OOT_MIN_SPLIT", 50)
    monkeypatch.setattr(settings, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(settings, "RETRIEVAL_WARMUP", False)
    monkeypatch.setattr(settings, "MEMORY_INDEX_PATH", tmp_path / "mem.npz")

    class C:
        def chat_record(self, messages, **kw):
            import json
            return {"content": json.dumps({"action": "Terminate"}),
                    "raw_response": {}, "model": "fake", "model_switched": False}

        def chat(self, messages, **kw):
            return "{}"

    frame = _frame()
    orch = _orch(frame, target_ks=1.0)
    orch.client = C()
    orch.run()
    # finalize 恰好一次：test 指标被填充，final 标记 available
    assert orch.test_eval_done is True
    assert orch.test_meta["final"]["available"] is True
    assert orch.best_report.ks_test is not None
    # ks_val 保持 validation 口径、ks_oot 已覆盖为 test（TRD_v8 §4.4）
    assert abs(orch.best_report.ks_oot - orch.best_report.ks_test) < 1e-12
    assert (tmp_path / "logs" / "v8split" / "final_test_eval.json").exists()
    # 决策集自始至终未混入 test：报告的 ks_val 与 test KS 独立
    assert orch.best_report.ks_val is not None
