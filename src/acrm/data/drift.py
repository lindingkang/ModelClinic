"""时序切分 / 漂移分析 / 事件选择（ADR-1 / FR-20）。

以 issue_d 为横轴构造 (train, oot) 时序切分，训练基线 LightGBM（无 agent），
在 OOT 打分算 KS 衰减 Δ = ks_train_base - ks_oot，用于挑选刷新事件。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import settings
from src.acrm.metrics import build_metric_report
from ..models import lgbm as lgbm_module


def parse_date(x) -> pd.Timestamp:
    """把 'YYYY-MM-DD' / 'YYYY-MM' / (y, m) 元组解析成 Timestamp。"""
    if isinstance(x, (tuple, list)):
        return pd.Timestamp(year=int(x[0]), month=int(x[1]), day=1)
    s = str(x).strip()
    return pd.to_datetime(s)


def filter_window(df: pd.DataFrame, start, end) -> pd.DataFrame:
    """返回 issue_d ∈ [start, end] 的子集。"""
    s = parse_date(start)
    e = parse_date(end)
    issue = pd.to_datetime(df["issue_d"])
    return df[(issue >= s) & (issue <= e)].reset_index(drop=True)


def split_train_oot(df, train_start, train_end, oot_start, oot_end):
    """切分训练 / OOT 窗口。"""
    train = filter_window(df, train_start, train_end)
    oot = filter_window(df, oot_start, oot_end)
    return train, oot


def annual_default_rate(df: pd.DataFrame) -> pd.Series:
    """分年违约率（y=1 比例）。index 为年份。"""
    issue = pd.to_datetime(df["issue_d"])
    return df.groupby(issue.dt.year)["y"].mean()


def train_baseline_and_score(train_df, oot_df, feature_cols,
                             valid_frac: float = 0.2, n_estimators: int = None,
                             strategy: str = "base") -> dict:
    """训练基线模型并对 OOT 打分，返回指标 dict（含 ks_train/ks_oot/psi_oot/delta）。"""
    n = len(train_df)
    if valid_frac > 0 and n >= 50:
        valid_df = train_df.sample(frac=valid_frac, random_state=settings.SEED)
        tr_df = train_df.drop(valid_df.index).reset_index(drop=True)
    else:
        valid_df = None
        tr_df = train_df

    model, info = lgbm_module.train(tr_df, feature_cols, "y", valid_df,
                                    strategy=strategy, n_estimators=n_estimators)

    train_scores = lgbm_module.predict(model, train_df, feature_cols)
    oot_scores = lgbm_module.predict(model, oot_df, feature_cols)
    report = build_metric_report(
        train_scores, train_df["y"].values,
        oot_scores, oot_df["y"].values,
        sample_sizes={
            "train": len(train_df), "valid": 0 if valid_df is None else len(valid_df),
            "oot": len(oot_df),
            "good": int((train_df["y"] == 0).sum()),
            "bad": int((train_df["y"] == 1).sum()),
        },
    )
    delta = report.ks_train - report.ks_oot
    return {
        "ks_train": report.ks_train,
        "ks_oot": report.ks_oot,
        "psi_oot": report.psi_oot,
        "auc_oot": report.auc_oot,
        "gap": report.gap,
        "delta": delta,
        "n_train": len(train_df),
        "n_oot": len(oot_df),
        "model": model,
        "train_scores": train_scores,
        "oot_scores": oot_scores,
    }


def label_drift_type(delta: float) -> str:
    """按漂移幅度粗标场景类型（对齐论文 Behavioral / Mild-Stable / Structural）。"""
    if delta >= 0.03:
        return "structural"
    if delta >= 0.01:
        return "behavioral"
    return "mild_stable"