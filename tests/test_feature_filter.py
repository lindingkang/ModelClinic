"""Feature Filter 确定性过滤（FR-3）。"""
import numpy as np
import pandas as pd
import pytest

from src.acrm.agents.feature_filter import filter_features


def _dfs():
    rng = np.random.RandomState(0)
    n = 500
    train = pd.DataFrame({
        "stable_informative": np.concatenate([rng.normal(0, 1, 250), rng.normal(3, 1, 250)]),
        "unstable": np.concatenate([rng.normal(0, 1, 250), rng.normal(3, 1, 250)]),
        "constant": 1.0,
        "y": np.array([0] * 250 + [1] * 250),
    })
    # unstable：OOT 分布相对 train 明显漂移（PSI 超阈）
    oot = pd.DataFrame({
        "stable_informative": np.concatenate([rng.normal(0, 1, 200), rng.normal(3, 1, 200)]),
        "unstable": np.concatenate([rng.normal(5, 1, 200), rng.normal(-2, 1, 200)]),
        "constant": 1.0,
    })
    return train, oot


def test_filter_removes_unstable_and_constant():
    train, oot = _dfs()
    kept, removed = filter_features(
        ["stable_informative", "unstable", "constant"], train, oot,
        psi_threshold=0.10, iv_weak_threshold=0.02)
    removed_names = {r["name"] for r in removed}
    assert "unstable" in removed_names
    assert "constant" in removed_names
    assert "stable_informative" in kept


def test_filter_empty_candidates():
    assert filter_features([], None, None) == ([], [])