"""PSI（总体 + 逐特征，FR-21，确定性纯函数）。

PSI = Σ_bins (actual% - expected%) · ln(actual% / expected%)。
切点由 expected 分布的分位数确定，再对 actual 计数；0 计数用 epsilon 平滑。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def psi(expected_scores, actual_scores, bins: int = 10, epsilon: float = 1e-4) -> float:
    """计算总体 PSI。

    参数:
        expected_scores: 基线/生产总体的打分分布。
        actual_scores: 当前（OOT/刷新后）的打分分布。
        bins: 分档数。
        epsilon: 0 计数平滑值（避免 log0 / 除 0）。

    边界:
        - actual 为空 -> 抛 ValueError。
        - expected 全为同一值（无信息）-> 0.0。
    """
    expected = np.asarray(expected_scores, dtype=float)
    actual = np.asarray(actual_scores, dtype=float)

    if actual.size == 0:
        raise ValueError("psi: actual 分布为空")

    if expected.size == 0:
        return 0.0

    # 以 expected 分位数定切点；固定切点后对 actual 计数
    edges = np.unique(np.quantile(expected, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        # expected 全为同一值，无信息
        return 0.0

    interior = edges[1:-1]
    n_bins = len(interior) + 1
    e_bin = np.digitize(expected, interior)
    a_bin = np.digitize(actual, interior)

    e_counts = np.bincount(e_bin, minlength=n_bins).astype(float)
    a_counts = np.bincount(a_bin, minlength=n_bins).astype(float)

    e_pct = e_counts / expected.size
    a_pct = a_counts / actual.size

    e_pct[e_pct == 0.0] = epsilon
    a_pct[a_pct == 0.0] = epsilon

    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def _to_codes(values) -> np.ndarray:
    """把任意序列（数值或类别）转成数值码，便于分箱计算 PSI。"""
    s = pd.Series(values)
    if s.dtype == object or s.dtype.name == "category" or s.dtype.kind in "OSU":
        return pd.factorize(s)[0].astype(float)
    return s.to_numpy(dtype=float)


def psi_features(expected_df: pd.DataFrame, actual_df: pd.DataFrame,
                 bins: int = 10) -> dict:
    """逐特征 PSI：expected=基线总体分布，actual=当前分布。

    对每列调用 psi()（类别列先 factorize 成码）。
    """
    result = {}
    common = [c for c in expected_df.columns if c in actual_df.columns]
    for c in common:
        e = _to_codes(expected_df[c])
        a = _to_codes(actual_df[c])
        try:
            result[c] = psi(e, a, bins=bins)
        except ValueError:
            result[c] = 0.0
    return result