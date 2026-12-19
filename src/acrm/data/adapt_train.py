"""近期窗口训练原语（v9，Adapt(mode=adapt_train) 确定性底层）。

- `slice_recent_window`：按 issue_d 取最近 N 天 / 最近 f 比例子集（替换 train_df 用）。
- `recent_decay_weights`：短半衰期近期加权（叠加 sample_weight 用）。
- `combine_weights`：既有权重 × 新权重 → 归一。

纯函数、无全局状态；失败一律返回 (None, reason)/None（调用方降级 no-op），不抛异常。
窗口只由 train_df 的 issue_d 决定，永不读取 val/test（INV-1 不变量不变）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.acrm.data.reweight import normalize_weights, time_decay_weights


def slice_recent_window(train_df, window_days=None, window_frac=None):
    """按 issue_d 切最近窗口，返回 (sliced|None, meta)。

    - window_days 优先：cutoff = max(issue_d) - window_days，取 issue_d >= cutoff。
    - 否则 window_frac：按 issue_d 升序 mergesort 后取尾部 ceil(len*frac) 行。
    - 无 issue_d 列 / 空帧 / 切片为空 / frac 非法 → (None, {"reason": ...})。
    """
    meta: dict = {}
    try:
        if train_df is None or len(train_df) == 0 or "issue_d" not in train_df.columns:
            return None, {"reason": "missing_issue_d_or_empty"}
        days = None
        if window_days is not None:
            try:
                days = float(window_days)
            except (TypeError, ValueError):
                return None, {"reason": "invalid_days"}
            if not np.isfinite(days) or days <= 0:
                return None, {"reason": "invalid_days"}
        if days is None:
            try:
                frac = float(window_frac)
            except (TypeError, ValueError):
                return None, {"reason": "invalid_frac"}
            if not np.isfinite(frac) or frac <= 0 or frac > 1:
                return None, {"reason": "invalid_frac"}
            n_keep = int(np.ceil(len(train_df) * frac))
            n_keep = max(1, min(n_keep, len(train_df)))
            df = train_df.sort_values("issue_d", kind="mergesort")
            sliced = df.tail(n_keep)
        else:
            dates = pd.to_datetime(train_df["issue_d"], errors="coerce")
            valid = dates.notna()
            if not valid.any():
                return None, {"reason": "all_nat_issue_d"}
            cutoff = dates[valid].max() - pd.Timedelta(days=days)
            sliced = train_df[valid & (dates >= cutoff)]
        if sliced is None or len(sliced) == 0:
            return None, {"reason": "empty_slice"}
        sliced = sliced.reset_index(drop=True)
        s_dates = pd.to_datetime(sliced["issue_d"], errors="coerce")
        meta = {
            "n_before": int(len(train_df)),
            "n_after": int(len(sliced)),
            "days_covered": (float((s_dates.max() - s_dates.min()).days)
                             if s_dates.notna().any() else 0.0),
        }
        if days is not None:
            meta["cutoff"] = str(pd.to_datetime(train_df["issue_d"], errors="coerce").max()
                                 - pd.Timedelta(days=days))
            meta["window_days"] = float(days)
        else:
            meta["window_frac"] = float(frac)
        return sliced, meta
    except Exception as e:  # noqa: BLE001 确定性降级，不抛
        return None, {"reason": f"error:{e}"}


def recent_decay_weights(train_df, half_life_days: int = 90):
    """近期加权（短半衰期）；无 issue_d / 全 NaT → None（调用方 no-op）。"""
    try:
        if train_df is None or len(train_df) == 0 or "issue_d" not in train_df.columns:
            return None
        dates = pd.to_datetime(train_df["issue_d"], errors="coerce")
        if not dates.notna().any():
            return None
        w = time_decay_weights(dates, half_life_days)
        if w is None or len(w) != len(train_df):
            return None
        return w
    except Exception:
        return None


def combine_weights(w_base, w_new):
    """既有权重 × 新权重 → 归一；任一为 None → 返回另一侧（或全 1）；长度不符回退。"""
    try:
        if w_new is None and w_base is None:
            return None
        if w_new is None:
            return normalize_weights(w_base)
        if w_base is None:
            return normalize_weights(w_new)
        b = np.asarray(w_base, dtype=float)
        n = np.asarray(w_new, dtype=float)
        if len(b) != len(n) or len(b) == 0:
            return normalize_weights(n)
        return normalize_weights(b * n)
    except Exception:
        return None if w_new is None else normalize_weights(
            np.ones(len(np.asarray(w_new))))
