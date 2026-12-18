"""IV 数值正确性（FR-21，FeatureFilter 输入）。"""
import numpy as np
import pytest

from src.acrm.metrics.iv import iv


def test_iv_known():
    np.random.seed(0)
    fv = np.concatenate([np.random.normal(0, 1, 200), np.random.normal(3, 1, 200)])
    y = np.array([0] * 200 + [1] * 200)
    assert iv(fv, y) == pytest.approx(9.301352255779443, abs=1e-4)


def test_iv_constant():
    y = np.array([0] * 200 + [1] * 200)
    assert iv(np.ones(400), y) == 0.0


def test_iv_informative_above_weak_threshold():
    np.random.seed(0)
    fv = np.concatenate([np.random.normal(0, 1, 200), np.random.normal(3, 1, 200)])
    y = np.array([0] * 200 + [1] * 200)
    assert iv(fv, y) > 0.02


def test_iv_all_nan():
    # 全 NaN 特征：IV 记为 0.0（弱特征，应被 FeatureFilter 以 IV 剔除）
    fv = np.full(200, np.nan)
    y = np.array([0] * 100 + [1] * 100)
    assert iv(fv, y) == 0.0