"""目标标签映射（ADR-2，FR-17）。"""
import pandas as pd

from src.acrm.data.target import map_target, map_target_series


def test_map_target():
    assert map_target("Charged Off") == 1
    assert map_target("Default") == 1
    assert map_target("Late (31-120 days)") == 1
    assert map_target("Late (120+ days)") == 1
    assert map_target("Fully Paid") == 0
    assert map_target("Does not meet the credit policy. Status:Charged Off") == 1
    assert map_target("Does not meet the credit policy. Status:Fully Paid") == 0


def test_map_target_drop_intermediate():
    assert map_target("Current") is None
    assert map_target("In Grace Period") is None
    assert map_target("Late (16-30 days)") is None
    assert map_target("Issued") is None
    assert map_target(None) is None


def test_map_target_series():
    s = pd.Series(["Charged Off", "Fully Paid", "Current"])
    y, drop = map_target_series(s)
    assert y.iloc[0] == 1.0
    assert y.iloc[1] == 0.0
    assert pd.isna(y.iloc[2])  # NaN 表示 DROP
    assert drop == 1