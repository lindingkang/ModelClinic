"""泄露列清单（FR-18，唯一真相源）。

集中维护三类列，供 Rule Stream（FR-7c）、cohort DSL 解释器、FeatureSelect
共同引用，避免多处分散导致漏拦。

分类依据 `docs/01_数据探查笔记.md` §泄露高风险列清单（以实际落盘的 151 列名为准）。
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# 禁用列（look-ahead 泄露，部署/训练/客群/特征一律禁用）
# ---------------------------------------------------------------------------
# 还款表现类（放款之后才产生，与目标强相关）
_PAYMENT_PERFORMANCE = {
    "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "recoveries", "collection_recovery_fee",
    "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d",
    "pymnt_plan",  # 是否已进入还款计划：放款后新增，具 look-ahead 风险
}

# 事后查询类（放款后最后一次信用拉取/FCRA 查询结果）
_POST_HOC_QUERY = {
    "last_credit_pull_d", "last_fico_range_high", "last_fico_range_low",
    "policy_code",  # 2013 后才有、事后标记
}

# 困难/结算类（hardship / debt settlement / settlement）
_HARDSHIP_SETTLEMENT = {
    "hardship_flag", "hardship_type", "hardship_reason", "hardship_status",
    "hardship_amount", "hardship_start_date", "hardship_end_date",
    "hardship_length", "hardship_dpd", "hardship_loan_status",
    "hardship_payoff_balance_amount", "hardship_last_payment_amount",
    "orig_projected_additional_accrued_interest",
    "deferral_term", "payment_plan_start_date", "disbursement_method",
    "debt_settlement_flag", "debt_settlement_flag_date",
    "settlement_status", "settlement_date", "settlement_amount",
    "settlement_percentage", "settlement_term",
}

LEAKAGE_COLUMNS = _PAYMENT_PERFORMANCE | _POST_HOC_QUERY | _HARDSHIP_SETTLEMENT


# ---------------------------------------------------------------------------
# 无用列（标识 / 自由文本；zip_code 首段属"造特征"阶段，超出本期范围）
# ---------------------------------------------------------------------------
USELESS_COLUMNS = {
    "id", "member_id", "url", "desc", "title", "emp_title", "zip_code",
}


# ---------------------------------------------------------------------------
# 明确非泄露、但需区分的借款时点历史信用状态列（可用特征）
# ---------------------------------------------------------------------------
ALLOWED_HISTORY_COLUMNS = {
    "acc_now_delinq", "delinq_amnt", "pub_rec", "pub_rec_bankruptcies",
    "collections_12_mths_ex_med", "chargeoff_within_12_mths",
    "tax_liens", "mths_since_last_major_derog", "mths_since_last_delinq",
    "mths_since_last_record",
}


def is_leakage(col: str) -> bool:
    """判断某列是否为泄露列（包含大小写/空白规范化）。"""
    return str(col).strip().lower() in {c.lower() for c in LEAKAGE_COLUMNS}


def is_useless(col: str) -> bool:
    """判断某列是否为无用列（标识/自由文本）。"""
    return str(col).strip().lower() in {c.lower() for c in USELESS_COLUMNS}


def is_allowed_history(col: str) -> bool:
    """判断某列是否为借款时点历史信用状态（可用、非泄露）。"""
    return str(col).strip().lower() in {c.lower() for c in ALLOWED_HISTORY_COLUMNS}


def is_usable(col: str) -> bool:
    """判断某列是否可用（非泄露、非无用）。"""
    return (not is_leakage(col)) and (not is_useless(col))


def leakage_in(fields) -> list:
    """返回 fields 中命中的泄露列名（供 Rule Stream 复用的便捷函数）。"""
    hits = []
    for f in fields:
        if f is None:
            continue
        if is_leakage(str(f)):
            hits.append(str(f))
    return hits