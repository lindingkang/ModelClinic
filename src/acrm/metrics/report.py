"""MetricReport 组装（FR-21 / FR-5）。

把各集打分与标签组装成结构化 MetricReport。
PSI 约定（见开发说明）：expected = 基线模型在训练总体的打分分布，
actual = 当前模型在 OOT 总体的打分分布。

v8：新增 `build_dual_report`——同时报告 validation / test 双口径 + prevalence；
单口径组装仍走 `build_metric_report`（由 compute_metrics / compute_eval_report 调用）。
"""
from __future__ import annotations

import numpy as np

from src.acrm.types import MetricReport
from .ks import ks_statistic, gap, calibrated_ks
from .psi import psi
from .auc import auc


def _bad_rate(scores, y) -> float | None:
    y = np.asarray(y)
    if y.size == 0:
        return None
    return float(y.mean())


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


def build_dual_report(train_scores, train_y,
                      val_scores, val_y,
                      test_scores=None, test_y=None,
                      psi_features=None, iv_features=None,
                      sample_sizes=None, calibrator=None) -> MetricReport:
    """双口径报告（v8）：validation 决策口径 + test（可选）终报口径。

    - 必填 val；test 缺省时 ks_test 等字段为 None（报告显示 —）。
    - `ks_test_calibrated`：应用 calibrator 后的 test KS（单调校准下与 ks_test 相同）。
    - `bad_rate_*`：各集坏账率（prevalence），KS 跨期不可比风险的显式提示。
    """
    report = build_metric_report(train_scores, train_y, val_scores, val_y,
                                 psi_features=psi_features, iv_features=iv_features,
                                 sample_sizes=sample_sizes)
    report.ks_val = report.ks_oot          # 运行期别名：ks_oot = validation KS
    report.auc_val = report.auc_oot
    report.psi_val = report.psi_oot
    report.eval_set = "val"
    report.bad_rate_train = _bad_rate(train_scores, train_y)
    report.bad_rate_val = _bad_rate(val_scores, val_y)
    if test_scores is not None and test_y is not None:
        report.ks_test = ks_statistic(test_scores, test_y)
        report.auc_test = auc(test_scores, test_y)
        report.psi_test = psi(train_scores, test_scores)
        report.bad_rate_test = _bad_rate(test_scores, test_y)
        report.ks_test_calibrated = calibrated_ks(test_scores, test_y, calibrator)
    return report
