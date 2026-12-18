"""目标标签映射（ADR-2，FR-17）。

二分类违约标签：
- 坏(=1)：`Charged Off` / `Default` / `Late (31-120 days)` / `Late (120+ days)`
  及 `Does not meet the credit policy. Status:*` 变体；
- 好(=0)：`Fully Paid`；
- 其余（`Current` / `In Grace Period` / `Late (16-30 days)` / `Issued` / NaN / 未知）
  返回 None 并 DROP。
"""
from __future__ import annotations

import math
from typing import Optional

_BAD_STATUS = {
    "charged off",
    "default",
    "late (31-120 days)",
    "late (120+ days)",
}
_GOOD_STATUS = {"fully paid"}

_POLICY_PREFIX = "does not meet the credit policy. status:"


def map_target(loan_status) -> Optional[int]:
    """把 loan_status 映射为 y ∈ {0, 1}；无法确定时返回 None（DROP）。"""
    if loan_status is None:
        return None
    if isinstance(loan_status, float) and math.isnan(loan_status):
        return None

    s = str(loan_status).strip()
    low = s.lower()

    if low in _GOOD_STATUS:
        return 0
    if low in _BAD_STATUS:
        return 1

    # policy 变体：Does not meet the credit policy. Status:<X>  -> 按 <X> 映射
    if low.startswith(_POLICY_PREFIX):
        inner = s.split("Status:", 1)[-1].strip().lower()
        if inner in _BAD_STATUS:
            return 1
        if inner in _GOOD_STATUS:
            return 0
        return None

    # 兼容简写 "Does not meet policy:<X>"
    if low.startswith("does not meet the credit policy") or low.startswith("does not meet policy"):
        rest = s.split(":", 1)[-1].strip().lower() if ":" in s else ""
        if rest in _BAD_STATUS:
            return 1
        if rest in _GOOD_STATUS:
            return 0
        return None

    return None


def map_target_series(loan_status_series) -> tuple:
    """对整列映射，返回 (y: pd.Series[int|float], drop_count: int)。

    y 中 DROP 样本记为 NaN；drop_count 为被剔除样本数。
    """
    import pandas as pd

    y = loan_status_series.map(map_target)
    drop_count = int(y.isna().sum())
    return y, drop_count