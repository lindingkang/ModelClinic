"""Alignment Stream —— no-DPO 确定性替代（FR-10 / FR-11 / ADR-5，纯函数）。

论文用 DPO 内化专家偏好；本项目无卡，用复合偏好评分器 + best-of-N 选择替代：
    R(τ) = α·Rperf − β·Cstab − γ·Cgap ,  (α,β,γ)=(1.0, 2.0, 1.5)
- Rperf = OOT 上 KS 恢复（ks_oot - trigger_ks）
- Cstab = 最终 PSI（越低越好）
- Cgap  = |训练 KS − OOT KS|（越低越好）

偏好优先级：稳定性 > 泛化 > 原始性能。
** 均为 no-DPO surrogate，非 DPO 对齐的等价实现 **
"""
from __future__ import annotations

from src.acrm.types import Plan, MetricReport

DEFAULT_WEIGHTS = (1.0, 2.0, 1.5)  # (α, β, γ)


def score(metric, trigger_ks: float, weights=DEFAULT_WEIGHTS) -> float:
    """复合偏好评分（no-DPO surrogate，确定性纯函数）。"""
    alpha, beta, gamma = weights
    if isinstance(metric, MetricReport):
        ks_oot = metric.ks_oot
        psi_oot = metric.psi_oot
        gap = metric.gap
    else:
        ks_oot = float(metric.get("ks_oot", 0.0))
        psi_oot = float(metric.get("psi_oot", 0.0))
        gap = float(metric.get("gap", 0.0))

    rperf = ks_oot - trigger_ks
    cstab = psi_oot
    cgap = gap
    return alpha * rperf - beta * cstab - gamma * cgap


def select_best(plans: list, scores: list) -> Plan:
    """best-of-N 选择：返回复合偏好得分最高的计划（纯函数，BUG-7 加固）。

    校验：plans 非空；plans 与 scores 长度一致；scores 不含 None（None 不可比较）。
    """
    if not plans:
        raise ValueError("select_best: plans 为空")
    if len(plans) != len(scores):
        raise ValueError(
            f"select_best: plans({len(plans)}) 与 scores({len(scores)}) 长度不一致")
    if any(s is None for s in scores):
        raise ValueError("select_best: scores 含 None，无法比较（候选未评分）")
    best_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
    return plans[best_idx]


def rank_plans(metrics: list, trigger_ks: float, weights=DEFAULT_WEIGHTS) -> list:
    """对一组 MetricReport 按复合评分降序排序，返回 [(idx, score), ...]。"""
    scored = [(i, score(m, trigger_ks, weights)) for i, m in enumerate(metrics)]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored