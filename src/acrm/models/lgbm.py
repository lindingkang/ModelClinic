"""LightGBM 训练 / OOT 打分封装（TRD §4.4）。

- train(): 二分类训练，valid 集 early stopping，返回 (model, 训练/valid 指标)。
- predict_oot(): 不对 OOT 重拟合，直接打分（打分越高越坏）。
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from config import settings
from src.acrm.metrics.ks import ks_statistic
from .solver import map_intent


def _base_params() -> dict:
    return {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "n_estimators": 500,
        "random_state": settings.SEED,
        "verbosity": -1,
        "n_jobs": 4,
    }


def train(train_df, feature_cols, y_col: str = "y", valid_df=None,
          strategy: str = "base", n_estimators: int = None, fast: bool = False,
          sample_weight=None):
    """训练 LightGBM 二分类模型。

    `fast=True`（HR-7）：preliminary 便宜评估，限制树数量（权威指标仍由正式训练给出）。
    `sample_weight`（v8）：Adapt(reweight) 的样本权重，长度必须等于 train_df；
    长度不符时忽略并告警（不阻断训练）。
    返回 (model, dict)：model 为 LGBMClassifier；dict 含 train_ks / valid_ks。
    """
    params = _base_params()
    if fast and n_estimators is None:
        n_estimators = settings.PRELIM_ESTIMATORS
    if n_estimators is not None:
        params["n_estimators"] = int(n_estimators)
    params.update(map_intent(strategy))

    X = train_df[feature_cols]
    y = train_df[y_col].astype(int)

    w = None
    if sample_weight is not None:
        try:
            w_arr = np.asarray(sample_weight, dtype=float)
            if len(w_arr) == len(X) and np.all(np.isfinite(w_arr)) and np.all(w_arr >= 0):
                w = w_arr
            else:
                import logging
                logging.getLogger(__name__).warning(
                    "sample_weight 长度不符或含非法值，忽略（len=%d vs %d）",
                    len(w_arr), len(X))
        except Exception:
            w = None

    model = lgb.LGBMClassifier(**params)

    if valid_df is not None:
        Xv = valid_df[feature_cols]
        yv = valid_df[y_col].astype(int)
        model.fit(
            X, y,
            sample_weight=w,
            eval_set=[(Xv, yv)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        valid_ks = ks_statistic(
            model.predict_proba(Xv, num_iteration=model.best_iteration_)[:, 1], yv)
    else:
        model.fit(X, y, sample_weight=w)
        valid_ks = None

    train_scores = predict(model, train_df, feature_cols)
    train_ks = ks_statistic(train_scores, y)

    return model, {"train_ks": train_ks, "valid_ks": valid_ks,
                   "weighted": bool(w is not None)}


def predict(model, df, feature_cols) -> np.ndarray:
    """打分（越高越像坏样本 = 违约，取正类概率）。"""
    iters = getattr(model, "best_iteration_", None)
    if isinstance(iters, int) and iters > 0:
        return model.predict_proba(df[feature_cols], num_iteration=iters)[:, 1]
    return model.predict_proba(df[feature_cols])[:, 1]


def shap_contributions(model, df, feature_cols, max_features: int | None = 20) -> dict:
    """LightGBM 原生 SHAP 贡献（HR-3：Explanation 的 typed input）。

    使用 `pred_contrib=True`（等价 TreeSHAP，无需额外 shap 依赖）。
    返回 {feature: {"mean_abs": float, "mean_signed": float}}，按 mean_abs 降序取前 `max_features`；
    `max_features=None` 时返回全部（FeatureSelect 需要全量 SHAP）。失败时返回 {}（不阻断主流程）。
    """
    try:
        iters = getattr(model, "best_iteration_", None)
        kwargs = {"pred_contrib": True}
        if isinstance(iters, int) and iters > 0:
            kwargs["num_iteration"] = iters
        contrib = np.asarray(model.predict(df[feature_cols], **kwargs))
    except Exception:
        return {}
    if contrib.ndim != 2 or contrib.shape[1] < len(feature_cols) + 1:
        return {}
    values = contrib[:, :len(feature_cols)]
    out = {}
    for i, name in enumerate(feature_cols):
        col = values[:, i]
        out[str(name)] = {
            "mean_abs": float(np.mean(np.abs(col))),
            "mean_signed": float(np.mean(col)),
        }
    if max_features is None:
        return dict(sorted(out.items(), key=lambda kv: -kv[1]["mean_abs"]))
    top = sorted(out.items(), key=lambda kv: -kv[1]["mean_abs"])[:max_features]
    return dict(top)