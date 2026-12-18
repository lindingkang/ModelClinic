"""指标计算纯函数集合（FR-21）。

打分方向约定：模型打分越高越像坏样本（违约），标签 y=1 为坏。
KS / PSI / Gap / AUC / IV 全部为确定性纯函数（无 I/O、无全局状态）。
"""
from .ks import ks_statistic, gap
from .psi import psi, psi_features
from .auc import auc
from .iv import iv
from .report import build_metric_report

__all__ = [
    "ks_statistic",
    "gap",
    "psi",
    "psi_features",
    "auc",
    "iv",
    "build_metric_report",
]