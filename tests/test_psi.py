"""PSI 数值正确性（FR-21）。"""
import warnings

import numpy as np
import pandas as pd
import pytest

from src.acrm.metrics.psi import psi, psi_features


def test_psi_identical():
    x = np.random.RandomState(0).normal(0, 1, 5000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-4)


def test_psi_known_shift():
    np.random.seed(0)
    exp = np.random.normal(0, 1, 10000)
    act = np.random.normal(0.3, 1, 10000)
    assert psi(exp, act) == pytest.approx(0.10786702091105663, abs=1e-6)


def test_psi_monotonic_shift():
    np.random.seed(0)
    exp = np.random.normal(0, 1, 10000)
    act_small = np.random.normal(0.3, 1, 10000)
    act_big = np.random.normal(0.8, 1, 10000)
    assert 0 < psi(exp, act_small) < psi(exp, act_big)


def test_psi_zero_bin():
    # actual 集中在极窄区间 -> 多档 0 计数，epsilon 平滑后结果有限可算
    exp = np.linspace(0, 1, 1000)
    act = np.ones(1000) * 0.5
    val = psi(exp, act)
    assert np.isfinite(val)
    assert val > 0


def test_psi_constant_expected():
    expected = np.ones(100)
    actual = np.linspace(0, 1, 100)
    assert psi(expected, actual) == 0.0


def test_psi_all_nan():
    # 全 NaN 无信息：不 crash，返回 0.0（边界：无信息分布）
    expected = np.full(100, np.nan)
    actual = np.full(50, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert psi(expected, actual) == 0.0


def test_psi_features_all_nan_column():
    # 单一全 NaN 特征列：PSI 记为 0.0，不影响其余列
    e = pd.DataFrame({"allnan": np.full(100, np.nan),
                      "shifted": np.linspace(0, 1, 100)})
    a = pd.DataFrame({"allnan": np.full(50, np.nan),
                      "shifted": np.linspace(0.2, 0.8, 50)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = psi_features(e, a)
    assert res["allnan"] == 0.0
    assert res["shifted"] > 0.0