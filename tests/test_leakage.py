"""泄露列清单归类（FR-18）。"""
from src.acrm.data.leakage import (is_leakage, is_useless, is_allowed_history,
                                   leakage_in)


def test_is_leakage():
    assert is_leakage("total_pymnt")
    assert is_leakage("last_fico_range_high")
    assert is_leakage("policy_code")
    assert is_leakage("recoveries")
    assert is_leakage("hardship_flag")
    assert not is_leakage("annual_inc")
    assert not is_leakage("fico_range_low")


def test_is_useless():
    assert is_useless("id")
    assert is_useless("member_id")
    assert is_useless("desc")
    assert not is_useless("addr_state")


def test_is_allowed_history():
    assert is_allowed_history("acc_now_delinq")
    assert is_allowed_history("pub_rec")
    assert not is_allowed_history("total_pymnt")


def test_leakage_in():
    hits = leakage_in(["total_pymnt", "annual_inc", "last_credit_pull_d", None])
    assert set(hits) == {"total_pymnt", "last_credit_pull_d"}