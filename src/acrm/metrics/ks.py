"""KS 与 Gap（FR-21，确定性纯函数）。

KS 定义：将模型打分按分位数切分成 decile 档，逐档累计好/坏样本经验 CDF，
取 |CDF_good - CDF_bad| 的最大值。
打分方向：scores 越高越像坏样本（y=1）。
"""
from __future__ import annotations

import warnings

import numpy as np


def ks_statistic(scores, y, bins: int = 10) -> float:
    """计算 KS 统计量。

    参数:
        scores: 模型打分（越高越坏），np.ndarray 或可转数组。
        y: 二分类标签，1=坏，0=好。
        bins: 分档数（默认十分位 decile）。

    边界处理:
        - 好/坏任一类为空 -> 0.0 并发出 warning（无区分度，非法数据由上层拦截）。
        - 切点去重后有效档数 < 2 -> 0.0。
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y)

    total_good = int(np.sum(y == 0))
    total_bad = int(np.sum(y == 1))
    if total_good == 0 or total_bad == 0:
        warnings.warn("ks_statistic: 单一类别，返回 0.0（无区分度）")
        return 0.0

    # 十分位切点（去重，打分离散时避免空档）
    edges = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        return 0.0

    interior = edges[1:-1]
    bin_idx = np.digitize(scores, interior)  # 值域 [0, len(interior)]
    n_bins = len(interior) + 1

    good_counts = np.bincount(bin_idx[y == 0], minlength=n_bins).astype(float)
    bad_counts = np.bincount(bin_idx[y == 1], minlength=n_bins).astype(float)

    cdf_good = np.cumsum(good_counts / total_good)
    cdf_bad = np.cumsum(bad_counts / total_bad)
    return float(np.max(np.abs(cdf_good - cdf_bad)))


def gap(ks_train: float, ks_oot: float) -> float:
    """训练 KS 与 OOT KS 之差的绝对值（FR-21）。"""
    return float(abs(ks_train - ks_oot))


def calibrated_ks(scores, y, calibrator=None, bins: int = 10) -> float:
    """校准后 KS（v8）：先应用 calibrator 再算 KS。

    单调校准（isotonic/Platt/prior logit 平移）不改变排序 → KS 与原值相同；
    该指标主要用于报告口径统一与部署阈值评估。calibrator 为 None → 普通 KS。
    """
    from src.acrm.models.calibration import apply_calibrator
    s = apply_calibrator(calibrator, scores)
    return ks_statistic(s, y, bins=bins)