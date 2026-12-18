"""KS / Gap 数值正确性（FR-21）。"""
import warnings

import numpy as np
import pytest

from src.acrm.metrics.ks import ks_statistic, gap


def test_ks_known():
    # 完全可分：好样本低分、坏样本高分（打分越高越坏）-> KS=1.0
    scores = np.concatenate([np.arange(5) / 10 + 0.1, np.arange(5) / 10 + 0.6])
    y = np.array([0] * 5 + [1] * 5)
    assert ks_statistic(scores, y) == pytest.approx(1.0, abs=1e-6)


def test_ks_single_class():
    scores = np.array([0.1, 0.2, 0.3])
    y = np.array([1, 1, 1])
    with pytest.warns(UserWarning):
        assert ks_statistic(scores, y) == 0.0


def test_gap():
    assert gap(0.45, 0.40) == pytest.approx(0.05, abs=1e-9)
    assert gap(0.40, 0.45) == pytest.approx(0.05, abs=1e-9)