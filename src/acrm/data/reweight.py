"""确定性样本重加权（v8，Adapt(mode=reweight) 底层实现）。

- `time_decay_weights`：越接近当前（最大日期）权重越大，半衰期可配。
- `density_ratio_weights`：估计 P(train)/P(ref) 密度比作为 importance weight。
- `normalize_weights`：均值归一（失败回退全 1）。
- `Reweighter`：可选类封装，异常一律恒等回退。

全部为纯函数/无全局状态，失败降级为全 1（no-op），保证主流程不崩。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_weights(w) -> np.ndarray:
    """把权重归一化到均值 1；和/均值为 0 或非法时回退全 1。"""
    arr = np.asarray(w, dtype=float)
    if arr.size == 0:
        return arr
    finite = np.isfinite(arr)
    arr = np.where(finite, arr, 0.0)
    mean = float(np.mean(arr))
    if not np.isfinite(mean) or mean <= 1e-12:
        return np.ones_like(arr)
    out = arr / mean
    return np.clip(out, 1e-6, 1e6)


def time_decay_weights(dates, half_life_days: int = 180) -> np.ndarray:
    """时间衰减权重：weight = 0.5 ** (age_days / half_life_days)。

    age 以最大日期为 0 向前计算。空/全 NaT/非法 half_life -> 全 1。
    """
    try:
        s = pd.to_datetime(pd.Series(list(dates)), errors="coerce")
    except Exception:
        return np.ones(0)
    n = len(s)
    if n == 0:
        return np.ones(0)
    try:
        half_life = float(half_life_days)
    except (TypeError, ValueError):
        half_life = 180.0
    if not np.isfinite(half_life) or half_life <= 0:
        return np.ones(n)
    valid = s.notna()
    if not valid.any():
        return np.ones(n)
    latest = s[valid].max()
    age_days = (latest - s).dt.total_seconds().to_numpy() / 86400.0
    w = np.power(0.5, np.nan_to_num(age_days, nan=0.0) / half_life)
    return normalize_weights(w)


def density_ratio_weights(train_X, ref_X, clip: float = 10.0) -> np.ndarray:
    """密度比 importance weight（train vs ref），失败回退全 1。

    用逻辑回归区分 train(1)/ref(0)，w = p/(1-p) 并截断到 [1/clip, clip]。
    """
    try:
        X = np.asarray(train_X, dtype=float)
        R = np.asarray(ref_X, dtype=float)
    except Exception:
        return np.ones(0)
    if X.ndim != 2 or R.ndim != 2 or X.shape[1] != R.shape[1]:
        return np.ones(len(X))
    if len(X) == 0 or len(R) == 0:
        return np.ones(len(X))
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    try:
        from sklearn.linear_model import LogisticRegression
        Xall = np.vstack([X, R])
        y = np.concatenate([np.ones(len(X)), np.zeros(len(R))])
        clf = LogisticRegression(max_iter=500, solver="lbfgs")
        clf.fit(Xall, y)
        p = clf.predict_proba(X)[:, 1]
        p = np.clip(p, 1e-4, 1 - 1e-4)
        w = p / (1.0 - p)
    except Exception:
        return np.ones(len(X))
    try:
        clip = float(clip)
    except (TypeError, ValueError):
        clip = 10.0
    if not np.isfinite(clip) or clip <= 1.0:
        clip = 10.0
    w = np.clip(w, 1.0 / clip, clip)
    return normalize_weights(w)


class Reweighter:
    """重加权器（fit/transform 恒等回退）。"""

    def __init__(self, method: str = "none", half_life_days: int = 180, clip: float = 10.0):
        self.method = str(method or "none")
        self.half_life_days = int(half_life_days or 180)
        self.clip = float(clip or 10.0)
        self.weights_ = None
        self.failed = False

    def fit(self, train_df, ref_df=None) -> "Reweighter":
        try:
            if self.method == "time_decay" and "issue_d" in getattr(train_df, "columns", []):
                self.weights_ = time_decay_weights(train_df["issue_d"], self.half_life_days)
            elif self.method == "density_ratio" and ref_df is not None:
                cols = [c for c in train_df.columns
                        if c in ref_df.columns and c not in ("y", "issue_d")]
                self.weights_ = density_ratio_weights(
                    train_df[cols].to_numpy(), ref_df[cols].to_numpy(), self.clip)
            else:
                self.weights_ = np.ones(len(train_df))
        except Exception:
            self.weights_ = np.ones(len(train_df))
            self.failed = True
        if len(self.weights_) != len(train_df):
            self.weights_ = np.ones(len(train_df))
            self.failed = True
        return self

    def transform(self, train_df) -> np.ndarray:
        if self.weights_ is None or len(self.weights_) != len(train_df):
            return np.ones(len(train_df))
        return self.weights_
