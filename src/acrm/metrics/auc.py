"""AUC（ROC 面积，FR-21，确定性纯函数）。

使用 Mann-Whitney U 统计量等价实现（average rank 平序处理），
与 sklearn roc_auc_score 在坏=1 为正类、无平序或平序平均秩下结果一致。
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import rankdata


def auc(scores, y) -> float:
    """计算 ROC AUC（坏 y=1 为正类）。

    边界：好/坏任一类为空 -> 0.5（无信息）并 warning。
    """
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y)

    pos = scores[y == 1]
    neg = scores[y == 0]
    if pos.size == 0 or neg.size == 0:
        warnings.warn("auc: 单一类别，返回 0.5（无信息）")
        return 0.5

    n1 = pos.size
    n0 = neg.size
    ranks = rankdata(scores, method="average")
    sum_rank_pos = float(np.sum(ranks[y == 1]))
    # Mann-Whitney U -> AUC
    return (sum_rank_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0)