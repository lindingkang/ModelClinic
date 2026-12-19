"""概率校准（v8，确定性；Adapt(mode=calibrate) 底层实现）。

- `PriorCorrector`：先验修正（logit 平移到目标坏账率）。
- `fit_isotonic` / `fit_platt`：单调/参数化校准（sklearn 不可用时回退恒等）。
- `apply_calibrator`：统一应用入口（calibrator 为 None 时原样返回）。
- `reset_threshold`：按目标通过率重设阈值。

约束：单调校准不改变排序（KS 不变）；本模块只影响校准后指标与部署阈值，
不改变模型本身。失败一律回退恒等并打 flag，保证主流程不崩。
"""
from __future__ import annotations

import numpy as np


class _IdentityCalibrator:
    """恒等校准器（失败回退用）。"""

    method = "identity"
    failed = True

    def fit(self, scores, y=None):  # noqa: ARG002
        return self

    def transform(self, scores):
        return np.asarray(scores, dtype=float)


def _sanitize(scores) -> np.ndarray:
    arr = np.asarray(scores, dtype=float)
    return np.nan_to_num(arr, nan=0.5, posinf=1.0 - 1e-9, neginf=1e-9)


def _clip01(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 1e-9, 1.0 - 1e-9)


class PriorCorrector:
    """先验修正：logit(p) + log(target/(1-target)) - log(train/(1-train))。

    单调变换（KS 不变），把分数校准到目标坏账率的量纲。单类/非法目标率回退恒等。
    """

    method = "prior"
    failed = False

    def __init__(self, target_prevalence: float | None = None):
        self.target_prevalence = target_prevalence
        self.offset_ = 0.0

    def fit(self, scores, y):
        try:
            y = np.asarray(y).astype(int)
            train_rate = float(y.mean())
            target = float(self.target_prevalence) if self.target_prevalence else None
            if (y.size == 0 or train_rate <= 0.0 or train_rate >= 1.0
                    or target is None or not (0.0 < target < 1.0)):
                self.failed = True
                self.offset_ = 0.0
                return self
            self.offset_ = float(np.log(target / (1 - target))
                                 - np.log(train_rate / (1 - train_rate)))
        except Exception:
            self.failed = True
            self.offset_ = 0.0
        return self

    def transform(self, scores):
        if self.failed or self.offset_ == 0.0:
            return _sanitize(scores)
        p = _clip01(_sanitize(scores))
        logit = np.log(p / (1 - p)) + self.offset_
        return 1.0 / (1.0 + np.exp(-logit))


def _sklearn():
    try:
        from sklearn.isotonic import IsotonicRegression  # noqa: F401
        from sklearn.linear_model import LogisticRegression  # noqa: F401
        return True
    except Exception:
        return False


class _SklearnCalibrator:
    """sklearn 包装（isotonic / platt）。样本不足或拟合失败 → 恒等。"""

    def __init__(self, method: str):
        self.method = method
        self.failed = True
        self._model = None

    def fit(self, scores, y):
        try:
            X = _sanitize(scores).reshape(-1, 1)
            y = np.asarray(y).astype(int)
            if y.size < 2 or len(np.unique(y)) < 2:
                return self
            if self.method == "isotonic":
                from sklearn.isotonic import IsotonicRegression
                m = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                m.fit(X.ravel(), y)
            else:
                from sklearn.linear_model import LogisticRegression
                m = LogisticRegression(max_iter=500)
                m.fit(X, y)
            self._model = m
            self.failed = False
        except Exception:
            self.failed = True
            self._model = None
        return self

    def transform(self, scores):
        X = _sanitize(scores)
        if self.failed or self._model is None:
            return X
        try:
            if self.method == "isotonic":
                return np.clip(self._model.predict(X), 0.0, 1.0)
            return self._model.predict_proba(X.reshape(-1, 1))[:, 1]
        except Exception:
            return X


def fit_isotonic(scores, y):
    """isotonic 校准；sklearn 缺失/样本不足 → 恒等。"""
    if not _sklearn():
        return _IdentityCalibrator().fit(scores, y)
    return _SklearnCalibrator("isotonic").fit(scores, y)


def fit_platt(scores, y):
    """Platt 缩放（logistic on score）；sklearn 缺失/样本不足 → 恒等。"""
    if not _sklearn():
        return _IdentityCalibrator().fit(scores, y)
    return _SklearnCalibrator("platt").fit(scores, y)


def fit_calibrator(method: str, scores, y, target_prevalence=None):
    """按 method 装配校准器（none → None）。未知 method 回退恒等。"""
    method = str(method or "none").lower()
    if method == "none":
        return None
    if method == "prior":
        return PriorCorrector(target_prevalence=target_prevalence).fit(scores, y)
    if method == "isotonic":
        return fit_isotonic(scores, y)
    if method == "platt":
        return fit_platt(scores, y)
    return _IdentityCalibrator().fit(scores, y)


def apply_calibrator(calibrator, scores) -> np.ndarray:
    """统一应用入口；None → 原分数。"""
    if calibrator is None:
        return _sanitize(scores)
    try:
        return _sanitize(calibrator.transform(scores))
    except Exception:
        return _sanitize(scores)


def reset_threshold(scores, target_rate: float | None) -> float:
    """按目标通过率（好样本占比）重设阈值：threshold = quantile(1 - target_rate)。"""
    arr = _sanitize(scores)
    try:
        rate = float(target_rate)
    except (TypeError, ValueError):
        return float(np.quantile(arr, 0.5)) if arr.size else 0.5
    if not (0.0 < rate < 1.0) or arr.size == 0:
        return float(np.quantile(arr, 0.5)) if arr.size else 0.5
    return float(np.quantile(arr, 1.0 - rate))
