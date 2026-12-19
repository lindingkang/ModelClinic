"""Adapt 专家（v8 新增，单一专家多模式：cohort / reweight / calibrate / adapt_train）。

- `cohort`：客群/窗口调整（吸收原 DataSelect，复用 cohort DSL 解释执行 + 最小样本护栏）。
- `reweight`：时间衰减 / 密度比 importance weighting（确定性，写入 sample_weight，
  由编排器 refit 生效）。
- `calibrate`：先验修正 / isotonic / Platt 校准（确定性，拟合在 validation 上；
  单调校准不改变 KS，仅影响校准后指标与部署阈值）。
- `adapt_train`：近期窗口 / 增量 fine-tune 接口桩（本轮不落地，永不改状态）。

失败一律降级 no-op + 诊断 flag，不改变状态（快照-回滚语义要求专家以「替换」更新 context）。
"""
from __future__ import annotations

import numpy as np

from config import settings
from src.acrm.agents.base import Specialist
from src.acrm.types import Outcome, ReweightSpec, CalibrationSpec
from src.acrm.data.reweight import Reweighter
from src.acrm.models import calibration as calib
from src.acrm.models import lgbm

MODES = ("cohort", "reweight", "calibrate", "adapt_train")
REWEIGHT_KEYS = ("method", "half_life_days", "clip")
CALIBRATE_KEYS = ("method", "target_prevalence", "threshold")


def normalize_mode(mode) -> str:
    """mode 规范化（纯函数，可单测）：未知/缺失回退 cohort。"""
    m = str(mode or "").strip().lower()
    return m if m in MODES else "cohort"


def _filter_params(config: dict, keys) -> dict:
    return {k: config[k] for k in keys if k in config}


class AdaptAgent(Specialist):
    """FR-Adapt：按 mode 分派的统一适应专家。"""

    def execute(self, context: dict) -> Outcome:
        config = context.get("config", {}) or {}
        mode = normalize_mode(config.get("mode") or context.get("adapt_mode"))
        context["adapt_mode"] = mode
        try:
            if mode == "cohort":
                return self._run_cohort(context, config)
            if mode == "reweight":
                return self._run_reweight(context, _filter_params(config, REWEIGHT_KEYS))
            if mode == "calibrate":
                return self._run_calibrate(context, _filter_params(config, CALIBRATE_KEYS))
            return self._run_adapt_train(context)
        except Exception as e:  # 确定性降级：不改状态
            return Outcome(
                diagnostic_flags={"adapt_failed": True, "adapt_mode": mode,
                                  "error": str(e)[:200]},
                detail=f"Adapt({mode}) 失败已降级：{e}",
            )

    # ------------------------------------------------------------------
    def _run_cohort(self, context: dict, config: dict) -> Outcome:
        # 复用原 DataSelectAgent（cohort DSL + 最小样本/空集护栏）；行为与 v7 一致。
        from src.acrm.agents.data_select import DataSelectAgent
        cfg_in = dict(config)
        cfg_in.pop("mode", None)
        saved = context.get("config")
        context["config"] = cfg_in
        try:
            out = DataSelectAgent(client=self.client).execute(context)
        finally:
            context["config"] = saved
        return out

    def _run_reweight(self, context: dict, params: dict) -> Outcome:
        method = str(params.get("method") or settings.REWEIGHT_MODE or "none").lower()
        if method == "none":
            return Outcome(detail="Adapt(reweight): method=none，跳过。",
                           diagnostic_flags={"reweighted": False})
        half_life = int(params.get("half_life_days", settings.REWEIGHT_HALF_LIFE_DAYS))
        clip = float(params.get("clip", settings.REWEIGHT_CLIP))
        train_df = context.get("train_df")
        if train_df is None or len(train_df) == 0:
            return Outcome(detail="Adapt(reweight): train_df 为空，跳过。",
                           diagnostic_flags={"reweighted": False})
        # density_ratio 的参考分布 = validation（决策口径；禁止用 test）。
        ref_df = context.get("val_df") if method == "density_ratio" else None
        rw = Reweighter(method=method, half_life_days=half_life, clip=clip).fit(train_df, ref_df)
        if rw.failed or rw.weights_ is None or len(rw.weights_) != len(train_df):
            return Outcome(detail="Adapt(reweight): 权重估计失败，恒等回退。",
                           diagnostic_flags={"reweighted": False, "reweight_failed": True})
        w = np.asarray(rw.weights_, dtype=float)
        context["sample_weight"] = w
        spec = ReweightSpec(method=method, half_life_days=half_life, clip=clip)
        context["reweight_spec"] = spec
        detail = (f"Adapt(reweight): method={method}, half_life={half_life}d, "
                  f"w_mean={float(w.mean()):.3f}, w_max={float(w.max()):.3f}。"
                  "权重将在下一次重训生效。")
        return Outcome(
            updated_metrics={"reweight_method": method},
            diagnostic_flags={"reweighted": True},
            detail=detail,
        )

    def _run_calibrate(self, context: dict, params: dict) -> Outcome:
        method = str(params.get("method") or settings.CALIBRATE_MODE or "none").lower()
        if method == "none":
            return Outcome(detail="Adapt(calibrate): method=none，跳过。",
                           diagnostic_flags={"calibrated": False})
        model = context.get("model")
        val_df = context.get("val_df")
        if val_df is None:
            val_df = context.get("oot_df")
        feature_cols = list(context.get("feature_cols", []) or [])
        if model is None or val_df is None or not feature_cols:
            return Outcome(detail="Adapt(calibrate): 缺 model/val/特征，跳过。",
                           diagnostic_flags={"calibrated": False, "calibrate_failed": True})
        scores = lgbm.predict(model, val_df, feature_cols)
        y = val_df["y"]
        target = params.get("target_prevalence", settings.CALIBRATE_TARGET_PREVALENCE)
        calibrator = calib.fit_calibrator(method, scores, y, target_prevalence=target)
        if calibrator is None or getattr(calibrator, "failed", False):
            return Outcome(detail="Adapt(calibrate): 拟合失败/样本不足，恒等回退。",
                           diagnostic_flags={"calibrated": False, "calibrate_failed": True})
        context["calibrator"] = calibrator
        spec = CalibrationSpec(method=method,
                               target_prevalence=(float(target) if target else None),
                               threshold=(float(params["threshold"])
                                          if params.get("threshold") is not None else None))
        context["calibration_spec"] = spec
        if spec.threshold is not None:
            spec.threshold = calib.reset_threshold(scores, spec.threshold)
        detail = (f"Adapt(calibrate): method={method}"
                  + (f", target_prevalence={spec.target_prevalence}" if spec.target_prevalence else "")
                  + "。单调校准不改变 KS；校准后指标在 finalize 的 test 评估中报告。")
        return Outcome(
            updated_metrics={"calibration_method": method},
            diagnostic_flags={"calibrated": True},
            detail=detail,
        )

    def _run_adapt_train(self, context: dict) -> Outcome:
        enabled = bool(getattr(settings, "ADAPT_TRAIN_ENABLED", False))
        if enabled:
            # 预留：近期窗口/近期加权/增量 fine-tune 在 v9 落地。
            return Outcome(detail="Adapt(adapt_train): 已启用但实现于 v9，本轮为桩。",
                           diagnostic_flags={"adapt_train_stub": True,
                                             "adapt_train_enabled": True})
        return Outcome(detail="Adapt(adapt_train): 桩（默认关闭），状态未变。",
                       diagnostic_flags={"adapt_train_stub": True,
                                         "adapt_train_enabled": False})
