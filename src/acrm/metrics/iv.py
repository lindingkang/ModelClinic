"""IV（信息值，FR-21，确定性纯函数，供 Feature Filter 输入）。

IV = Σ_bins (good% - bad%) · ln(good% / bad%)。
数值特征按分位数分箱，类别特征按枚举分箱；0 计数用 epsilon 平滑。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def _bin_indices(feature_values, bins: int) -> np.ndarray:
    """把特征值分箱成整数序号（NaN 归入 -1，后续剔除）。"""
    s = pd.Series(feature_values)
    if s.dtype.kind in "OSU" or s.dtype.name == "category":
        # 类别：factorize 成码；NaN 归 -1
        codes = pd.factorize(s, use_na_sentinel=True)[0]
        return codes.astype(int)
    # 数值：分位分箱
    vals = s.to_numpy(dtype=float)
    vvalid = vals[~np.isnan(vals)]
    if vvalid.size == 0:
        # 全 NaN 特征 -> 全部归 -1（剔除），IV 记为 0
        return np.full(len(vals), -1, dtype=int)
    edges = np.unique(np.quantile(vvalid, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        # 常数特征 -> 全 0 档（IV 将为 0）
        out = np.zeros(len(vals), dtype=int)
        out[np.isnan(vals)] = -1
        return out
    interior = edges[1:-1]
    idx = np.digitize(vals, interior)
    idx = idx.astype(int)
    idx[np.isnan(vals)] = -1
    return idx


def iv(feature_values, y, bins: int = 10, epsilon: float = 1e-4) -> float:
    """计算单特征的信息值 IV。

    参数:
        feature_values: 特征取值（数值或类别序列）。
        y: 二分类标签，1=坏，0=好。
        bins: 数值分箱数。
        epsilon: 0 计数平滑值。
    """
    idx = np.asarray(_bin_indices(feature_values, bins))
    y = np.asarray(y)

    total_good = int(np.sum(y == 0))
    total_bad = int(np.sum(y == 1))
    if total_good == 0 or total_bad == 0:
        warnings.warn("iv: 单一类别，返回 0.0")
        return 0.0

    valid = idx >= 0
    idx = idx[valid]
    yv = y[valid]
    if idx.size == 0:
        return 0.0

    n_bins = int(idx.max()) + 1
    good_counts = np.bincount(idx[yv == 0], minlength=n_bins).astype(float)
    bad_counts = np.bincount(idx[yv == 1], minlength=n_bins).astype(float)

    good_pct = good_counts / total_good
    bad_pct = bad_counts / total_bad
    good_pct[good_pct == 0.0] = epsilon
    bad_pct[bad_pct == 0.0] = epsilon

    return float(np.sum((good_pct - bad_pct) * np.log(good_pct / bad_pct)))