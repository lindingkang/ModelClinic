"""MetricReport 组装（FR-21 / FR-5）。

把各集打分与标签组装成结构化 MetricReport。
PSI 约定（见开发说明）：expected = 基线模型在训练总体的打分分布，
actual = 当前模型在 OOT 总体的打分分布。
"""
from __future__ import annotations

from src.acrm.types import MetricReport
from .ks import ks_statistic, gap
from .psi import psi
from .auc import auc


def build_metric_report(train_scores, train_y, oot_scores, oot_y,
                        psi_features=None, iv_features=None,
                        sample_sizes=None) -> MetricReport:
    """组装 MetricReport 纯函数。

    参数:
        train_scores/oot_scores: 训练/OOT 打分（越高越坏）。
        train_y/oot_y: 对应标签。
        psi_features/iv_features: 逐特征 PSI/IV 字典（可选）。
        sample_sizes: {train, valid, oot, good, bad} 样本量字典（可选）。
    """
    ks_train = ks_statistic(train_scores, train_y)
    ks_oot = ks_statistic(oot_scores, oot_y)
    psi_oot = psi(train_scores, oot_scores)
    auc_oot = auc(oot_scores, oot_y)

    return MetricReport(
        ks_train=ks_train,
        ks_oot=ks_oot,
        psi_oot=psi_oot,
        psi_features=dict(psi_features or {}),
        iv_features=dict(iv_features or {}),
        gap=gap(ks_train, ks_oot),
        auc_oot=auc_oot,
        sample_sizes=dict(sample_sizes or {}),
    )