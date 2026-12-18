"""AUC 数值正确性（FR-21）。"""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.acrm.metrics.auc import auc


def test_auc_known():
    np.random.seed(1)
    s = np.random.normal(0, 1, 500)
    y = (s + np.random.normal(0, 0.5, 500) > 0).astype(int)
    assert auc(s, y) == pytest.approx(roc_auc_score(y, s), abs=1e-6)


def test_auc_single_class():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert auc(np.array([0.1, 0.2]), np.array([1, 1])) == 0.5