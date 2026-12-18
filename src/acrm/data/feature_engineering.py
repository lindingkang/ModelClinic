"""特征扩张 Phase 0（FR-19，先于 agent，一次性前置构造）。

目标：把可用原始列扩充到 200~400 列的 feature catalog，交给 FeatureSelect /
FeatureFilter 做选/筛。所有构造特征只用借款时点及之前的信息（无 look-ahead）。

注意：该模块只做"选/筛"用的 catalog 构造，不"造"新语义特征（论文能力天花板）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .loader import parse_issue_d

# 需要特殊解析的文本/比率列
_PCT_COLS = ["int_rate", "revol_util"]
_TERM_COL = "term"
_EMP_COL = "emp_length"

# 需 one-hot 的类别列
_ONEHOT_COLS = [
    "home_ownership", "verification_status", "purpose", "term",
    "initial_list_status", "application_type", "verification_status_joint",
    "addr_state",
]

# 信用史 / 逾期相关列（用于聚合构造）
_CREDIT_HISTORY_COLS = [
    "open_acc", "total_acc", "num_accts_ever_120_pd", "num_tl_30dpd",
    "num_tl_90g_dpd_24m", "num_tl_120dpd_2m", "num_sats", "num_bc_tl",
    "num_il_tl", "num_rev_accts", "num_op_rev_tl",
]

# 非特征列（不进入 feature_cols）
_NON_FEATURE = {"issue_d", "y", "loan_status"}


def _to_pct(s: pd.Series) -> pd.Series:
    """'10.5%' -> 10.5（float32）。"""
    return pd.to_numeric(
        s.astype(str).str.replace("%", "", regex=False).str.strip(),
        errors="coerce",
    ).astype("float32")


def _parse_term(s: pd.Series) -> pd.Series:
    """' 36 months' -> 36。"""
    return s.astype(str).str.extract(r"(\d+)")[0].astype("float32")


def _parse_emp_length(s: pd.Series) -> pd.Series:
    """emp_length -> 年限数值：'< 1 year'=0, '10+ years'=10, 'N years'=N。"""
    out = np.full(len(s), np.nan, dtype="float32")
    t = s.astype(str).str.strip().str.lower()
    out[t.str.contains("< 1", regex=False).to_numpy()] = 0.0
    out[t.str.contains("10+", regex=False).to_numpy()] = 10.0
    digits = pd.to_numeric(t.str.extract(r"(\d+)")[0], errors="coerce").to_numpy(dtype="float32", na_value=np.nan)
    mask = np.isnan(out) & ~np.isnan(digits)
    out[mask] = digits[mask]
    return pd.Series(out, index=s.index, dtype="float32")


def _grade_ordinal(s: pd.Series) -> pd.Series:
    return s.astype(str).str[0].str.upper().map(
        lambda x: ord(x) - ord("A") if x and "A" <= x <= "G" else np.nan
    ).astype("float32")


def _subgrade_ordinal(s: pd.Series) -> pd.Series:
    # "A1" -> 0*5+1 ... "G5" -> 6*5+5
    letters = s.astype(str).str[0].str.upper().map(
        lambda x: ord(x) - ord("A") if x and "A" <= x <= "G" else np.nan)
    digits = s.astype(str).str[1].map(lambda x: int(x) if x.isdigit() else np.nan)
    return (letters * 5 + digits).astype("float32")


def build_catalog(df: pd.DataFrame) -> tuple:
    """在已加载/已映射目标的数据上构造 feature catalog。

    返回 (catalog_df, feature_cols)。catalog_df 含特征列 + issue_d（后续时序切分用）。
    y 由调用方通过 df['y'] 单独使用。
    """
    df = df.copy()

    # 1) 解析特殊列（先于 one-hot，因为 one-hot 要用原始列）
    for c in _PCT_COLS:
        if c in df.columns:
            df[c + "_num"] = _to_pct(df[c])
    if _TERM_COL in df.columns:
        df["term_num"] = _parse_term(df[_TERM_COL])
    if _EMP_COL in df.columns:
        df["emp_length_num"] = _parse_emp_length(df[_EMP_COL])
    if "grade" in df.columns:
        df["grade_ord"] = _grade_ordinal(df["grade"])
    if "sub_grade" in df.columns:
        df["sub_grade_ord"] = _subgrade_ordinal(df["sub_grade"])

    # 2) 时间特征
    # 注：绝对日历时间特征（issue_year/quarter/month、months_since_first_issue）在
    # train/OOT 间天然无重叠，恒 PSI 超大、等价时间泄露，故不构造；仅保留
    # `credit_age_months`（借款人自身信用史长度，合法且会随客群漂移）。
    if "issue_d" in df.columns:
        issue = df["issue_d"]
        if "earliest_cr_line" in df.columns:
            cr = df["earliest_cr_line"].map(parse_issue_d)
            df["credit_age_months"] = ((issue - cr).dt.days / 30.4375).astype("float32")

    # 3) 比率 / FICO 组合 / 信用史聚合
    if "annual_inc" in df.columns:
        inc = df["annual_inc"].replace(0, np.nan)
        for num, name in (("loan_amnt", "loan_amt_to_inc"),
                          ("installment", "installment_to_inc"),
                          ("funded_amnt", "funded_amt_to_inc")):
            if num in df.columns:
                df[name] = (df[num] / inc).astype("float32")

    if "fico_range_low" in df.columns and "fico_range_high" in df.columns:
        df["fico_mean"] = ((df["fico_range_low"] + df["fico_range_high"]) / 2).astype("float32")
        df["fico_range"] = (df["fico_range_high"] - df["fico_range_low"]).astype("float32")
    if "sec_app_fico_range_low" in df.columns and "sec_app_fico_range_high" in df.columns:
        df["sec_fico_mean"] = ((df["sec_app_fico_range_low"] + df["sec_app_fico_range_high"]) / 2).astype("float32")

    if "open_acc" in df.columns and "total_acc" in df.columns:
        df["open_to_total_acc"] = (df["open_acc"] / df["total_acc"].replace(0, np.nan)).astype("float32")
    if "revol_bal" in df.columns and "tot_cur_bal" in df.columns:
        df["revol_to_tot_bal"] = (df["revol_bal"] / df["tot_cur_bal"].replace(0, np.nan)).astype("float32")

    hist = [c for c in _CREDIT_HISTORY_COLS if c in df.columns]
    if hist:
        df["credit_hist_missing"] = df[hist].isna().sum(axis=1).astype("float32")
        df["credit_hist_sum"] = df[hist].sum(axis=1, min_count=1).astype("float32")

    # 4) one-hot 类别列（int8 控内存）
    oh_dfs = []
    for c in _ONEHOT_COLS:
        if c in df.columns:
            oh_dfs.append(pd.get_dummies(df[c], prefix=c, dtype="int8"))
            df = df.drop(columns=[c])

    # 5) 剔除原始文本/比率源列，保留解析后的数值版
    drop_cols = []
    for c in _PCT_COLS + [_TERM_COL, _EMP_COL]:
        if c in df.columns:
            drop_cols.append(c)
    df = df.drop(columns=drop_cols, errors="ignore")

    if oh_dfs:
        df = pd.concat([df] + oh_dfs, axis=1)

    # 6) 剔除剩余 object 列（grade/sub_grade/earliest_cr_line 已解析出数值版）
    obj_cols = [c for c in df.columns if df[c].dtype == object]
    df = df.drop(columns=obj_cols, errors="ignore")

    # 7) 数值下转
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")

    feature_cols = [c for c in df.columns if c not in _NON_FEATURE]
    return df, feature_cols