"""cohort DSL 解析与解释执行（决策 3 / FR-1，禁裸 SQL）。

结构化 JSON 递归过滤；field 必须过泄露白名单；obs_window ≤ 上限；
全 pandas 布尔掩码执行，零字符串拼接 SQL，零注入面。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.acrm.types import GuardrailViolation, RuleType
from .leakage import is_leakage

# 支持的叶子算子
_LEAF_OPS = {"eq", "neq", "in", "not_in", "gt", "gte", "lt", "lte", "between",
             "is_null", "not_null"}
_LOGIC_OPS = {"and", "or", "not"}


def _months_between(issue_dates: pd.Series, cutoff: pd.Timestamp) -> pd.Series:
    """issue_d 与 cutoff 之间的整月差（负值表示 issue_d 晚于 cutoff）。"""
    cutoff = pd.Timestamp(cutoff)
    years = cutoff.year - issue_dates.dt.year
    months = cutoff.month - issue_dates.dt.month
    return years * 12 + months


def eval_node(node, df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.Series:
    """递归求值一个过滤节点，返回布尔掩码 Series。"""
    if not isinstance(node, dict):
        raise ValueError(f"cohort_filter 节点必须是 dict，得到 {type(node)}")

    op = node.get("op")

    if op in _LOGIC_OPS:
        children = node.get("children", [])
        if op == "not":
            if len(children) != 1:
                raise ValueError("not 节点必须有且仅有一个 children 子节点")
            return ~eval_node(children[0], df, cutoff)
        masks = [eval_node(ch, df, cutoff) for ch in children]
        if not masks:
            raise ValueError("and/or 节点 children 不能为空")
        out = masks[0]
        for m in masks[1:]:
            out = out & m if op == "and" else out | m
        return out

    # 叶子节点
    if op not in _LEAF_OPS:
        raise ValueError(f"不支持的算子: {op}（支持 {sorted(_LEAF_OPS | _LOGIC_OPS)}）")

    field = node.get("field")
    if field is None:
        raise ValueError("叶子节点缺少 field")

    # 泄露拦截（FR-7c 三条路径之一：cohort field）
    if is_leakage(field):
        raise GuardrailViolation(
            rule=RuleType.LEAKAGE,
            message=f"Rejected: cohort 过滤字段 '{field}' 为泄露列，禁止使用。",
            detail={"field": field},
        )
    if field not in df.columns:
        raise ValueError(f"cohort 过滤字段 '{field}' 不存在于数据")

    col = df[field]
    value = node.get("value")

    if op == "eq":
        return col == value
    if op == "neq":
        return col != value
    if op == "in":
        vals = list(value) if value is not None else []
        return col.isin(vals)
    if op == "not_in":
        vals = list(value) if value is not None else []
        return ~col.isin(vals)
    if op == "gt":
        return col > value
    if op == "gte":
        return col >= value
    if op == "lt":
        return col < value
    if op == "lte":
        return col <= value
    if op == "between":
        lo, hi = value[0], value[1]
        return (col >= lo) & (col <= hi)
    if op == "is_null":
        return col.isna()
    if op == "not_null":
        return col.notna()

    raise ValueError(f"未实现算子 {op}")


def interpret(spec: dict, df: pd.DataFrame, cutoff_date,
              max_obs_window_days: int = None) -> pd.DataFrame:
    """解释执行 cohort DSL，返回过滤后的 DataFrame。

    参数:
        spec: {"obs_window": int|None, "perf_window": int|None, "cohort_filter": dict|None}
        df: 含 issue_d 列的数据（若 obs_window/perf_window 生效）。
        cutoff_date: 训练集"截断日"（通常为训练窗口结束日）。
        max_obs_window_days: 观察窗口上限（超限抛 GuardrailViolation(OBS_WINDOW)）。
    """
    if not isinstance(spec, dict):
        raise ValueError("cohort spec 必须是 dict")

    obs_window = spec.get("obs_window")
    perf_window = spec.get("perf_window")
    cohort_filter = spec.get("cohort_filter")

    if obs_window is not None:
        obs_window = int(obs_window)
        if max_obs_window_days is not None and obs_window > max_obs_window_days:
            raise GuardrailViolation(
                rule=RuleType.OBS_WINDOW,
                message=f"Rejected: 观察窗口 {obs_window}d 超过上限 {max_obs_window_days}d。",
                detail={"obs_window": obs_window, "threshold": max_obs_window_days},
            )

    cutoff = pd.Timestamp(cutoff_date)
    mask = pd.Series(True, index=df.index)

    if obs_window is not None and obs_window > 0 and "issue_d" in df.columns:
        issue = df["issue_d"]
        mask &= (issue <= cutoff) & (issue >= cutoff - pd.Timedelta(days=obs_window))

    if perf_window is not None and perf_window > 0 and "issue_d" in df.columns:
        months = _months_between(df["issue_d"], cutoff)
        mask &= months >= int(perf_window)

    if cohort_filter is not None:
        mask &= eval_node(cohort_filter, df, cutoff)

    return df[mask].reset_index(drop=True)


def validate_spec(spec: dict) -> list:
    """结构校验：返回问题列表（空=通过），不涉及数据。"""
    problems = []
    if not isinstance(spec, dict):
        return ["cohort spec 必须是 dict"]
    for k in ("obs_window", "perf_window"):
        v = spec.get(k)
        if v is not None and (not isinstance(v, (int, float)) or v < 0):
            problems.append(f"{k} 必须为非负整数或 None")
    cf = spec.get("cohort_filter")
    if cf is not None:
        if not isinstance(cf, dict):
            problems.append("cohort_filter 必须是 dict")
        elif cf.get("op") is None:
            problems.append("cohort_filter 缺少 op")
    return problems