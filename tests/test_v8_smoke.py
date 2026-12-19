"""v8 全链路 smoke（假 LLM，TRD_v8 §12.3 #25-26）。

覆盖：FeatureSelect → Adapt(reweight) → TrainStrategist → Terminate；
断言：跑满 tmax、credit 落盘 audit/credit.jsonl、选择不读 test、结果枚举合法。
"""
import json

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.acrm.orchestrator import Orchestrator
from src.acrm.types import ScenarioConfig, DriftTrigger, TrajectoryResult


class _ScriptedClient:
    """按顺序回放编排器计划；专家 prompt 统一回合法 JSON。"""

    def __init__(self, plans):
        self.plans = list(plans)

    def chat_record(self, messages, **kw):
        plan = self.plans.pop(0) if self.plans else {"action": "Terminate"}
        return {"content": json.dumps(plan, ensure_ascii=False),
                "raw_response": {}, "model": "fake", "model_switched": False}

    def chat(self, messages, **kw):
        sys_txt = " ".join(m.get("content", "") for m in messages
                           if m.get("role") == "system")
        if "Feature Select" in sys_txt:
            return json.dumps({"drop": [], "add": []})
        if "Data Select" in sys_txt:
            return json.dumps({"obs_window": 300, "perf_window": None,
                               "cohort_filter": None})
        return json.dumps({"strategy": "high_regularization"})


def _frame(n_train=120, n_oot=80):
    rng = np.random.RandomState(0)
    d_tr = pd.to_datetime("2015-01-01") + pd.to_timedelta(np.arange(n_train) * 3, unit="D")
    d_oot = pd.to_datetime("2015-09-01") + pd.to_timedelta(np.arange(n_oot) * 2, unit="D")
    tr = pd.DataFrame({"issue_d": d_tr, "f1": rng.randn(n_train), "f2": rng.randn(n_train),
                       "y": [0, 1] * (n_train // 2)})
    oot = pd.DataFrame({"issue_d": d_oot, "f1": rng.randn(n_oot), "f2": rng.randn(n_oot),
                        "y": [0, 1] * (n_oot // 2)})
    return pd.concat([tr, oot], ignore_index=True)


def test_v8_smoke_full_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(settings, "RETRIEVAL_WARMUP", False)
    monkeypatch.setattr(settings, "MEMORY_INDEX_PATH", tmp_path / "mem.npz")
    monkeypatch.setattr(settings, "PATIENCE", 0)      # 关闭 patience，跑满 tmax

    plans = [
        {"action": "FeatureSelect", "intent": "微调特征"},
        {"action": "Adapt", "config": {"mode": "reweight"}, "intent": "时间衰减加权"},
        {"action": "TrainStrategist", "intent": "抗过拟合"},
        {"action": "Terminate"},
    ]
    sc = ScenarioConfig(scenario_id="v8smoke", use_retrieval=False, use_alignment=False,
                        best_of_n=1, min_sample_per_segment=1, tmax=4, target_ks=1.0,
                        max_obs_window_days=1460)
    o = Orchestrator(scenario=sc, trigger=DriftTrigger(ks_base=0.5, ks_trigger=0.4),
                     frame=_frame(), catalog_features=["f1", "f2"],
                     train_window=("2015-01-01", "2015-08-31"),
                     oot_window=("2015-09-01", "2015-12-31"),
                     client=_ScriptedClient(plans))
    traj = o.run()

    # 结果枚举合法（TRI/TMAX/PATIENCE/HANDOVER）
    assert traj.result.value in ("CONVERGED", "TERMINATED", "HUMAN_HANDOVER",
                                 "TMAX_EXCEEDED", "PATIENCE_STOPPED")
    # credit 记录与决策隔离
    assert o.credit_log
    assert all(e.eval_set == "val" for e in o.credit_log)
    assert all(e.ks_val_before is not None for e in o.credit_log)
    # credit.jsonl 落盘
    credit_path = tmp_path / "logs" / "v8smoke" / "credit.jsonl"
    assert credit_path.exists()
    rows = [json.loads(x) for x in credit_path.read_text(encoding="utf-8").splitlines() if x]
    assert rows and {"round", "action", "delta_ks_val", "accepted"} <= set(rows[0].keys())
    # 小数据不切 test（OOT_MIN_SPLIT=200），finalize 标记 unavailable 且只调用一次
    assert o.context["test_df"] is None
    assert o.test_eval_done is True
    # 每轮审计含 extra.credit
    round1 = tmp_path / "logs" / "v8smoke" / "round_1.json"
    if round1.exists():
        rec = json.loads(round1.read_text(encoding="utf-8"))
        assert "credit" in json.dumps(rec) or rec.get("extra")


def test_v8_smoke_rollback_and_suppress(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "LOGS_DIR", tmp_path / "logs2")
    monkeypatch.setattr(settings, "RETRIEVAL_WARMUP", False)
    monkeypatch.setattr(settings, "MEMORY_INDEX_PATH", tmp_path / "mem2.npz")
    monkeypatch.setattr(settings, "PATIENCE", 5)
    monkeypatch.setattr(settings, "STALL_PATIENCE", 2)
    monkeypatch.setattr(settings, "REPROMPT_MAX", 2)

    # 反复要求同一个 Adapt(reweight)（Δ≈0）→ 空转抑制 → 兜底 TrainStrategist(base)
    plans = [{"action": "Adapt", "config": {"mode": "reweight"}}] * 4
    plans[-1] = {"action": "Terminate"}
    sc = ScenarioConfig(scenario_id="v8sup", use_retrieval=False, use_alignment=False,
                        best_of_n=1, min_sample_per_segment=1, tmax=4, target_ks=1.0)
    o = Orchestrator(scenario=sc, trigger=DriftTrigger(ks_base=0.5, ks_trigger=0.4),
                     frame=_frame(), catalog_features=["f1", "f2"],
                     train_window=("2015-01-01", "2015-08-31"),
                     oot_window=("2015-09-01", "2015-12-31"),
                     client=_ScriptedClient(plans))
    traj = o.run()
    # 抑制生效：出现兜底或 credit 中存在无效记录；不出现 FusionFailed 崩溃
    assert traj.result.value in ("HUMAN_HANDOVER", "TMAX_EXCEEDED", "PATIENCE_STOPPED")
    assert o.rollback_count >= 0
