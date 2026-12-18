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
          strategy: str = "base", n_estimators: int = None):
    """训练 LightGBM 二分类模型。

    返回 (model, dict)：model 为 LGBMClassifier；dict 含 train_ks / valid_ks。
    """
    params = _base_params()
    if n_estimators is not None:
        params["n_estimators"] = int(n_estimators)
    params.update(map_intent(strategy))

    X = train_df[feature_cols]
    y = train_df[y_col].astype(int)

    model = lgb.LGBMClassifier(**params)

    if valid_df is not None:
        Xv = valid_df[feature_cols]
        yv = valid_df[y_col].astype(int)
        model.fit(
            X, y,
            eval_set=[(Xv, yv)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        valid_ks = ks_statistic(
            model.predict_proba(Xv, num_iteration=model.best_iteration_)[:, 1], yv)
    else:
        model.fit(X, y)
        valid_ks = None

    train_scores = predict(model, train_df, feature_cols)
    train_ks = ks_statistic(train_scores, y)

    return model, {"train_ks": train_ks, "valid_ks": valid_ks}


def predict(model, df, feature_cols) -> np.ndarray:
    """打分（越高越像坏样本 = 违约，取正类概率）。"""
    iters = getattr(model, "best_iteration_", None)
    if isinstance(iters, int) and iters > 0:
        return model.predict_proba(df[feature_cols], num_iteration=iters)[:, 1]
    return model.predict_proba(df[feature_cols])[:, 1]