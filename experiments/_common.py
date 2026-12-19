"""实验脚本公共工具：事件加载 / 场景构建 / 数据准备 / HPO 基线。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from src.acrm.types import ScenarioConfig, DriftTrigger
from src.acrm.data import loader, feature_engineering, leakage

# HPO 搜索空间（optuna 未安装，用确定性网格替代；语义意图 -> solver 超参映射）
HPO_STRATEGIES = ["base", "generalization", "high_regularization", "more_capacity"]


def load_events() -> list:
    """取 DRIFT_EVENTS（settings）；为空时回退 docs/events.json。"""
    if settings.DRIFT_EVENTS:
        return list(settings.DRIFT_EVENTS)
    p = settings.PROJECT_ROOT / "docs" / "events.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return []


def find_event(events, scenario_id=None):
    if not events:
        raise SystemExit("无可用事件：请先运行 python -m experiments.drift_analysis")
    if scenario_id:
        for e in events:
            if e.get("event_id") == scenario_id:
                return e
        raise SystemExit(f"未找到场景 {scenario_id}，可用：{[e['event_id'] for e in events]}")
    return events[0]


def build_scenario(event, tmax=None, best_of_n=None, **overrides) -> ScenarioConfig:
    profile = dict(settings.SCENARIO_PROFILES.get(event.get("event_id"), {}) or {})
    cfg = ScenarioConfig(
        scenario_id=event.get("event_id", "event"),
        psi_threshold=profile.get("psi_threshold", settings.PSI_THRESHOLD),
        feature_psi_threshold=profile.get("feature_psi_threshold", settings.FEATURE_PSI_THRESHOLD),
        max_obs_window_days=profile.get("max_obs_window_days", settings.MAX_OBS_WINDOW_DAYS),
        min_sample_per_segment=profile.get("min_sample_per_segment", settings.MIN_SAMPLE_PER_SEGMENT),
        delta_trigger=profile.get("delta_trigger", settings.KS_DECAY_DELTA),
        tmax=int(tmax if tmax is not None else profile.get("tmax", settings.TMAX)),
        # HR-8：场景目标 OOT KS（默认 None → Orchestrator 回退到漂移前基线 ks_base）
        target_ks=profile.get("target_ks", event.get("target_ks")),
        protected_segments=list(profile.get("protected_segments", []) or []),
        target_ks_recovery_min=profile.get("target_ks_recovery_min", settings.TARGET_KS_RECOVERY_MIN),
        continue_on_unmet_terminate=profile.get(
            "continue_on_unmet_terminate", settings.CONTINUE_ON_UNMET_TERMINATE),
        best_of_n=int(best_of_n if best_of_n is not None else profile.get("best_of_n", settings.BEST_OF_N)),
        align_weights=tuple(profile.get("align_weights", settings.ALIGN_WEIGHTS)),
        iv_weak_threshold=profile.get("iv_weak_threshold", settings.IV_WEAK_THRESHOLD),
    )
    cfg.use_rules = True
    cfg.use_retrieval = True
    cfg.use_alignment = True
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def build_trigger(event) -> DriftTrigger:
    return DriftTrigger(
        ks_base=float(event.get("ks_base", 0.0)),
        ks_trigger=float(event.get("ks_trigger", 0.0)),
        delta=float(event.get("delta", 0.0)),
        psi_trigger=float(event.get("psi_trigger", 0.0)),
        date=str(event.get("date", "")),
    )


def prepare_data(event, train_subset=None, oot_subset=None, seed=42):
    """加载 + Phase0 特征扩张，按事件窗口切分并（可选）分层子集。

    返回 (frame, feature_cols, train_window, oot_window)。frame 为 catalog 后的
    训练∪OOT 样本（含 issue_d / y / 特征），供 Orchestrator 复用以保证四档同切分。
    """
    train_window = (event["train_start"], event["train_end"])
    oot_window = (event["oot_start"], event["oot_end"])

    # 加载完整缓存帧（秒级）→ 内存过滤到事件时间范围 → 再特征扩张
    full = loader.get_modeling_frame()
    s_ts = pd.to_datetime(train_window[0])
    e_ts = pd.to_datetime(oot_window[1])
    raw = full[(full["issue_d"] >= s_ts) & (full["issue_d"] <= e_ts)
               | full["issue_d"].isna()].reset_index(drop=True)
    del full
    catalog, feature_cols = feature_engineering.build_catalog(raw)
    del raw

    from src.acrm.data.drift import filter_window
    tr = filter_window(catalog, *train_window)
    oot = filter_window(catalog, *oot_window)

    if train_subset and train_subset < len(tr):
        tr = _stratified_sample(tr, train_subset, seed)
    if oot_subset and oot_subset < len(oot):
        oot = _stratified_sample(oot, oot_subset, seed) if oot_subset < len(oot) else oot

    frame = pd.concat([tr, oot], ignore_index=True)
    return frame, feature_cols, train_window, oot_window


def _stratified_sample(df, n, seed=42):
    if len(df) <= n:
        return df.reset_index(drop=True)
    good = df[df["y"] == 0]
    bad = df[df["y"] == 1]
    rate = float((df["y"] == 1).mean())
    nb = min(int(round(n * rate)), len(bad))
    ng = min(n - nb, len(good))
    nb = n - ng
    g = good.sample(n=ng, random_state=seed) if ng < len(good) else good
    b = bad.sample(n=nb, random_state=seed) if nb < len(bad) else bad
    return pd.concat([g, b]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def split_oot_df(oot_df, val_frac=None, min_split=None):
    """v8：OOT 时间切分公共助手（run_ablation 等非编排器路径复用）。

    返回 (val_df, test_df|None, meta)；样本不足/单类时折叠回全量 val。
    """
    val_frac = float(settings.OOT_VAL_FRAC if val_frac is None else val_frac)
    min_split = int(settings.OOT_MIN_SPLIT if min_split is None else min_split)
    meta = {"val_frac": val_frac, "test_available": False}
    if oot_df is None or len(oot_df) < 2 * min_split or "issue_d" not in oot_df.columns:
        return oot_df, None, meta
    df = oot_df.sort_values("issue_d", kind="mergesort").reset_index(drop=True)
    n_val = max(min_split, min(int(round(len(df) * val_frac)), len(df) - min_split))
    val_df = df.iloc[:n_val].reset_index(drop=True)
    test_df = df.iloc[n_val:].reset_index(drop=True)
    if val_df["y"].nunique() < 2 or test_df["y"].nunique() < 2:
        return oot_df, None, meta
    meta.update(test_available=True, val_size=len(val_df), test_size=len(test_df))
    return val_df, test_df, meta


def run_hpo_only(train_df, oot_df, feature_cols, seed=42, val_df=None):
    """HPO-Only 档：固定 stale cohort + 原始特征，仅确定性网格超参搜索。

    注：本机未装 optuna，用之的是确定性网格（语义意图 -> solver 超参映射），
    等价地位的超参优化替代，已在开发说明标注。
    v8：提供 val_df 时以 validation KS 选策略（决策口径），禁止用 test 选择。
    """
    from src.acrm.models import lgbm
    from src.acrm.agents.model_eval import compute_metrics, compute_eval_report

    valid_df = None
    if len(train_df) >= 50:
        valid_df = train_df.sample(frac=0.2, random_state=seed)

    decision_df = val_df if (settings.V8_ENABLED and val_df is not None) else oot_df
    best_report = None
    best_ks = -np.inf
    best_strategy = "base"
    for strategy in HPO_STRATEGIES:
        model, _ = lgbm.train(train_df, feature_cols, "y", valid_df=valid_df, strategy=strategy)
        report = compute_eval_report(model, train_df, decision_df, feature_cols,
                                     eval_name="val")
        if valid_df is not None:
            report.sample_sizes["valid"] = len(valid_df)
        ks_dec = report.ks_val if report.ks_val is not None else report.ks_oot
        if ks_dec > best_ks:
            best_ks = ks_dec
            best_report = report
            best_strategy = strategy

    return {
        "name": "hpo_only",
        "rounds": 1,
        "ks_train": best_report.ks_train,
        "ks_oot": best_report.ks_oot,
        "psi_oot": best_report.psi_oot,
        "gap": best_report.gap,
        "ks_val": getattr(best_report, "ks_val", None),
        "strategy": best_strategy,
        "report": best_report,
    }


def run_static_reweight(train_df, val_df, test_df, feature_cols, seed=42):
    """v9 静态基线档 reweight_only：确定性重加权原语 + base 策略。

    - 候选 method：time_decay / density_ratio；按 **validation KS** 选优
      （并列按固定顺序 time_decay → density_ratio）。
    - test 只在选优后一次性评估（不参与选择）。
    - 失败回退：全部 method 失败 → 无权重 base 训练，selection_detail 注明。
    """
    from src.acrm.models import lgbm
    from src.acrm.agents.model_eval import compute_eval_report
    from src.acrm.data.reweight import Reweighter

    valid_df = None
    if len(train_df) >= 50:
        valid_df = train_df.sample(frac=0.2, random_state=seed)
    detail = []
    best = None
    for method in ("time_decay", "density_ratio"):
        try:
            ref = val_df if method == "density_ratio" else None
            rw = Reweighter(method=method, half_life_days=settings.REWEIGHT_HALF_LIFE_DAYS,
                            clip=settings.REWEIGHT_CLIP).fit(train_df, ref)
            w = rw.weights_ if not rw.failed and rw.weights_ is not None else None
            model, _ = lgbm.train(train_df, feature_cols, "y", valid_df=valid_df,
                                  strategy="base", sample_weight=w)
            report = compute_eval_report(model, train_df, val_df, feature_cols,
                                         eval_name="val")
            if valid_df is not None:
                report.sample_sizes["valid"] = len(valid_df)
            ks_dec = float(report.ks_val if report.ks_val is not None else report.ks_oot)
            detail.append(f"{method}: ks_val={ks_dec:.4f}"
                          + ("（权重失败回退恒等）" if rw.failed else ""))
            cand = (ks_dec, ("time_decay", "density_ratio").index(method), method, model, report)
            if best is None or (-cand[0], cand[1]) < (-best[0], best[1]):
                best = cand
        except Exception as e:  # noqa: BLE001
            detail.append(f"{method}: 失败 {e}")
    if best is None:
        model, _ = lgbm.train(train_df, feature_cols, "y", valid_df=valid_df, strategy="base")
        report = compute_eval_report(model, train_df, val_df, feature_cols, eval_name="val")
        best = (float(report.ks_val or report.ks_oot), 0, "none", model, report)
        detail.append("全部 method 失败 → 无权重 base 回退")
    ks_val, _, method, model, report = best
    if test_df is not None and len(test_df) > 0:
        rep_t = compute_eval_report(model, train_df, test_df, feature_cols, eval_name="test")
        for k in ("ks_test", "auc_test", "psi_test", "bad_rate_test"):
            setattr(report, k, getattr(rep_t, k, None))
    return {
        "name": "reweight_only", "rounds": 1, "strategy": "base",
        "ks_train": report.ks_train, "ks_oot": report.ks_oot,
        "psi_oot": report.psi_oot, "gap": report.gap,
        "ks_val": getattr(report, "ks_val", None),
        "reweight_method": method, "selection_detail": "; ".join(detail),
        "report": report,
    }


def run_static_calibrate(train_df, val_df, test_df, feature_cols, seed=42):
    """v9 静态基线档 calibrate_only：确定性校准原语 + base 策略。

    - 候选：isotonic（恒可用）；CALIBRATE_TARGET_PREVALENCE 非空时追加 prior。
    - 校准器在 validation 上拟合，按 validation KS 选优
      （单调校准 KS 并列属预期，isotonic → prior 顺序 tie-break）。
    - test 一次性评估并写 ks_test_calibrated。
    """
    from src.acrm.models import lgbm
    from src.acrm.agents.model_eval import compute_eval_report
    from src.acrm.models import calibration as calib
    from src.acrm.metrics.ks import calibrated_ks

    valid_df = None
    if len(train_df) >= 50:
        valid_df = train_df.sample(frac=0.2, random_state=seed)
    model, _ = lgbm.train(train_df, feature_cols, "y", valid_df=valid_df, strategy="base")
    val_scores = lgbm.predict(model, val_df, feature_cols)
    y_val = val_df["y"].values

    methods = [("isotonic", None)]
    if settings.CALIBRATE_TARGET_PREVALENCE:
        methods.append(("prior", float(settings.CALIBRATE_TARGET_PREVALENCE)))
    detail = []
    best = None
    base_ks = None
    for i, (method, target) in enumerate(methods):
        calibrator = calib.fit_calibrator(method, val_scores, y_val, target_prevalence=target)
        if calibrator is None or getattr(calibrator, "failed", False):
            detail.append(f"{method}: 拟合失败/样本不足，恒等回退")
            continue
        ks_val = calibrated_ks(val_scores, y_val, calibrator)
        if base_ks is None:
            base_ks = ks_val
        detail.append(f"{method}: ks_val={ks_val:.4f}")
        cand = (ks_val, i, method, calibrator)
        if best is None or (-cand[0], cand[1]) < (-best[0], best[1]):
            best = cand
    method, calibrator = (("isotonic", None) if best is None
                          else (best[2], best[3]))
    report = compute_eval_report(model, train_df, val_df, feature_cols, eval_name="val")
    if valid_df is not None:
        report.sample_sizes["valid"] = len(valid_df)
    if test_df is not None and len(test_df) > 0:
        rep_t = compute_eval_report(model, train_df, test_df, feature_cols, eval_name="test")
        for k in ("ks_test", "auc_test", "psi_test", "bad_rate_test"):
            setattr(report, k, getattr(rep_t, k, None))
        test_scores = lgbm.predict(model, test_df, feature_cols)
        report.ks_test_calibrated = calibrated_ks(test_scores, test_df["y"].values, calibrator)
    if best is None:
        detail.append("全部 method 失败 → 未校准（恒等）")
    return {
        "name": "calibrate_only", "rounds": 1, "strategy": "base",
        "ks_train": report.ks_train, "ks_oot": report.ks_oot,
        "psi_oot": report.psi_oot, "gap": report.gap,
        "ks_val": getattr(report, "ks_val", None),
        "calibrate_method": method, "selection_detail": "; ".join(detail),
        "report": report,
    }


def run_orchestrator(event, scenario, trigger, frame, feature_cols,
                     train_window, oot_window) -> dict:
    """跑一档 orchestrator，返回报告摘要 dict。"""
    from src.acrm.orchestrator import Orchestrator

    orch = Orchestrator(
        scenario=scenario, trigger=trigger,
        frame=frame, catalog_features=feature_cols,
        train_window=train_window, oot_window=oot_window,
        subset_size=None,  # frame 已按需切分/子集
    )
    traj = orch.run()
    report = orch.best_report

    steps = traj.steps
    actions = [st.action.agent.value for st in steps]
    # v8：决策口径 = validation（ks_val）；无则回退 ks_oot（legacy）。
    def _dec(s):
        v = getattr(s, "ks_val", None)
        return float(v) if v is not None else float(s.ks_oot)
    ks_track = [_dec(st.state) for st in steps]
    if report is not None:
        dec_final = getattr(report, "ks_val", None)
        ks_track.append(float(dec_final) if dec_final is not None else float(report.ks_oot))
    best_ks = max(ks_track) if ks_track else None
    best_round = (ks_track.index(best_ks) + 1) if best_ks is not None else None
    try:
        target_ks = orch._target_ks()
    except Exception:
        target_ks = scenario.target_ks
    first_target_round = None
    if target_ks is not None:
        for i in range(len(steps)):
            post = _dec(steps[i + 1].state) if i + 1 < len(steps) else (
                (float(getattr(report, "ks_val")) if getattr(report, "ks_val", None) is not None
                 else float(report.ks_oot)) if report is not None else None)
            if post is not None and float(post) >= float(target_ks):
                first_target_round = i + 1
                break

    final_test = getattr(orch, "test_meta", {}).get("final") or {}
    return {
        "name": scenario.scenario_id,
        "rounds": len(traj.steps),
        "result": traj.result.value,
        "actions": actions,
        "best_ks_oot": best_ks,
        "best_round": best_round,
        "target_ks": target_ks,
        "first_target_round": first_target_round,
        "ks_train": None if report is None else report.ks_train,
        "ks_oot": None if report is None else report.ks_oot,
        "psi_oot": None if report is None else report.psi_oot,
        "gap": None if report is None else report.gap,
        # ---- v8 双口径 ----
        "ks_val": None if report is None else getattr(report, "ks_val", None),
        "ks_test": final_test.get("ks_test"),
        "auc_val": None if report is None else getattr(report, "auc_val", None),
        "auc_test": final_test.get("auc_test"),
        "ks_test_calibrated": final_test.get("ks_test_calibrated"),
        "bad_rate_train": None if report is None else getattr(report, "bad_rate_train", None),
        "bad_rate_val": None if report is None else getattr(report, "bad_rate_val", None),
        "bad_rate_test": final_test.get("bad_rate_test"),
        "rollback_count": getattr(orch, "rollback_count", 0),
        "rounds_since_best": getattr(orch, "rounds_since_best", 0),
        "credit": [  # 最近 10 条信用记录摘要
            {"round": e.round, "action": e.action, "mode": e.mode,
             "delta_ks_val": e.delta_ks_val, "accepted": e.accepted}
            for e in getattr(orch, "credit_log", [])[-10:]
        ],
        # BUG-2：带上 orchestrator 实际重校准后的触发点，供报告层统一「KS 恢复」口径。
        "trigger_ks": None if orch.trigger is None else orch.trigger.ks_trigger,
        "trigger_ks_base": None if orch.trigger is None else orch.trigger.ks_base,
        "report": report,
    }