"""v9：静态基线档 + converge 汇总工具（TRD_v9 §10.2 后半）。"""
import json

import numpy as np
import pandas as pd
import pytest

from config import settings
from experiments import _common
from experiments import report_converge


def _frames(n=400):
    rng = np.random.RandomState(0)
    d = pd.to_datetime("2015-01-01") + pd.to_timedelta(np.arange(n) * 2, unit="D")
    df = pd.DataFrame({"issue_d": d, "f1": rng.randn(n), "f2": rng.randn(n),
                       "y": [0, 1] * (n // 2)})
    train, val, test = df.iloc[:200].reset_index(drop=True), \
        df.iloc[200:300].reset_index(drop=True), df.iloc[300:].reset_index(drop=True)
    return train, val, test


def test_run_static_reweight_selects_on_val():
    train, val, test = _frames()
    row = _common.run_static_reweight(train, val, test, ["f1", "f2"])
    assert row["name"] == "reweight_only"
    assert row["ks_val"] is not None and row["strategy"] == "base"
    assert row["reweight_method"] in ("time_decay", "density_ratio", "none")
    # test 一次性评估（不参与选择）
    assert row["report"].ks_test is not None
    assert "ks_val=" in row["selection_detail"]


def test_run_static_calibrate_monotonic_note():
    train, val, test = _frames()
    row = _common.run_static_calibrate(train, val, test, ["f1", "f2"])
    assert row["name"] == "calibrate_only"
    assert row["calibrate_method"] in ("isotonic", "prior")
    rep = row["report"]
    assert rep.ks_val is not None
    assert rep.ks_test is not None and rep.ks_test_calibrated is not None
    # 单调校准（isotonic）保序：按分数排序后，校准值必须非降（单调性定义）
    from src.acrm.metrics.ks import ks_statistic, calibrated_ks
    from src.acrm.models import calibration as calib
    rng = np.random.RandomState(7)
    scores = rng.rand(300)
    y = (scores > np.quantile(scores, 0.5)).astype(int)   # 有单调信号的真值
    cal = calib.fit_isotonic(scores, y)
    transformed = cal.transform(scores)
    order = np.argsort(scores, kind="mergesort")
    assert np.all(np.diff(transformed[order]) >= -1e-12)
    # 校准后 KS 与原 KS 差异应很小（单调变换 + 分箱噪声级别）
    assert abs(calibrated_ks(scores, y, cal) - ks_statistic(scores, y)) < 0.05


def test_static_baseline_row_shapes():
    train, val, test = _frames(300)
    for fn, name in ((_common.run_static_reweight, "reweight_only"),
                     (_common.run_static_calibrate, "calibrate_only")):
        row = fn(train, val, None, ["f1", "f2"])     # test 不可用 → 字段 None 不崩
        assert row["name"] == name and row["report"].ks_test is None


def test_collect_event_from_sentinel_and_logs(tmp_path):
    # 造哨兵 + 轨迹 + credit + final_test_eval
    (tmp_path / "state").mkdir()
    logs = tmp_path / "logs" / "converge_x"
    logs.mkdir(parents=True)
    (tmp_path / "state" / "converge_x.json").write_text(json.dumps({
        "summary": {"result": "CONVERGED", "rounds": 2, "elapsed_s": 12.5,
                    "target_ks": 0.31, "ks_trigger": 0.31, "ks_base": 0.4,
                    "ks_oot": 0.315, "actions": ["TrainStrategist", "FeatureSelect"]}}),
        encoding="utf-8")
    steps = [{"round": 1, "state": {"ks_val": 0.30, "ks_oot": 0.30,
                                    "rollback_count": 0, "rounds_since_best": 0,
                                    "accepted": True}},
             {"round": 2, "state": {"ks_val": 0.312, "ks_oot": 0.312,
                                    "rollback_count": 1, "rounds_since_best": 1,
                                    "accepted": False}}]
    (logs / "trajectory_20260101_000000.json").write_text(json.dumps({"steps": steps}),
                                                          encoding="utf-8")
    (logs / "credit.jsonl").write_text("\n".join([
        json.dumps({"round": 1, "accepted": True, "delta_ks_val": 0.005,
                    "ks_val_after": 0.30}),
        json.dumps({"round": 2, "accepted": False, "delta_ks_val": -0.002,
                    "ks_val_after": 0.312}),
    ]) + "\n", encoding="utf-8")
    (logs / "final_test_eval.json").write_text(json.dumps({
        "test_eval": {"available": True, "ks_test": 0.309, "auc_test": 0.7,
                      "ks_test_calibrated": 0.309, "bad_rate_test": 0.2,
                      "test_size": 100}}), encoding="utf-8")

    row = report_converge.collect_event("x", tmp_path / "state", tmp_path / "logs")
    assert row["result"] == "CONVERGED" and row["rounds"] == 2
    # best 以 credit 执行后口径优先：max(0.30, 0.312, 0.312) = 0.312
    assert row["best_ks_val"] == pytest.approx(0.312)
    assert row["final_ks_val"] == pytest.approx(0.312)
    assert row["rollback_count"] == 1 and row["rounds_since_best"] == 1
    assert row["ks_test"] == 0.309 and row["bad_rate_test"] == 0.2
    assert row["n_credit"] == 2 and row["accept_rate"] == 0.5
    assert row["mean_delta"] == pytest.approx(0.0015)

    md = report_converge.render_md([row])
    assert "| x | CONVERGED |" in md and "0.3120" in md
    assert "prevalence" in md


def test_collect_event_missing_files(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "converge_y.json").write_text("{}", encoding="utf-8")
    row = report_converge.collect_event("y", tmp_path / "state", tmp_path / "logs")
    assert row["best_ks_val"] is None and row["ks_test"] is None
    md = report_converge.render_md([row])
    assert "| y |" in md and "—" in md      # 缺字段渲染破折号


def test_render_md_empty():
    assert "无可用 converge 哨兵" in report_converge.render_md([])


def test_main_writes_report(tmp_path, monkeypatch, capsys):
    import sys as _sys
    monkeypatch.setattr(_sys, "argv", [
        "prog", "--state-dir", str(tmp_path / "s"), "--logs-dir", str(tmp_path / "l"),
        "--out", str(tmp_path / "r.md")])
    assert report_converge.main() == 0
    assert (tmp_path / "r.md").exists()
    # 全缺哨兵 → 提示文本，退出 0
    out = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "收敛实验" in out


def test_run_ablation_includes_static_tiers():
    # --skip-static 参数存在；run_ablation 源码包含静态档调用（轻量静态断言）
    import inspect
    from experiments import run_ablation
    src = inspect.getsource(run_ablation)
    assert "--skip-static" in src and "run_static_reweight" in src \
        and "run_static_calibrate" in src
    args = run_ablation.parse_args.__doc__ or ""
    from experiments.report import DEFAULT_KEYS
    assert DEFAULT_KEYS.index("reweight_only") == 1
    assert DEFAULT_KEYS.index("calibrate_only") == 2
