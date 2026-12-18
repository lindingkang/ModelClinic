"""Feature Filter 专家（FR-3，确定性纯函数，不用 LLM）。

逐特征 PSI > 阈值、IV < 弱阈值 剔除不稳定/弱区分特征。稳定性判断不被 LLM 随机性污染。
"""
from __future__ import annotations

from src.acrm.metrics import psi, iv
from src.acrm.agents.base import Specialist
from src.acrm.types import Outcome


def filter_features(feature_cols, train_df, oot_df, y_col: str = "y",
                    psi_threshold: float = 0.10, iv_weak_threshold: float = 0.02):
    """确定性过滤（纯函数）：返回 (kept, removed)。

    removed 为 [{name, psi, iv, reason}]；reason ∈ {"PSI", "IV"}。
    """
    kept = []
    removed = []
    for f in feature_cols:
        if f not in train_df.columns or f not in oot_df.columns:
            removed.append({"name": f, "psi": None, "iv": None, "reason": "MISSING"})
            continue
        psi_val = psi(train_df[f], oot_df[f])
        iv_val = iv(train_df[f], train_df[y_col])
        if psi_val >= psi_threshold:
            removed.append({"name": f, "psi": float(psi_val), "iv": float(iv_val),
                            "reason": "PSI"})
        elif iv_val < iv_weak_threshold:
            removed.append({"name": f, "psi": float(psi_val), "iv": float(iv_val),
                            "reason": "IV"})
        else:
            kept.append(f)
    return kept, removed


class FeatureFilterAgent(Specialist):
    """确定性执行（FR-3）。context 需含 train_df / oot_df / feature 候选 / cfg。"""

    def execute(self, context: dict) -> Outcome:
        cfg = context["cfg"]
        config = context.get("config", {}) or {}
        candidates = list(
            config.get("features")
            or context.get("nominated_features")
            or context.get("feature_cols")
            or []
        )
        train_df = context["train_df"]
        oot_df = context["oot_df"]

        kept, removed = filter_features(
            candidates, train_df, oot_df, y_col="y",
            psi_threshold=cfg.feature_psi_threshold,
            iv_weak_threshold=cfg.iv_weak_threshold,
        )

        context["feature_cols"] = kept
        context["nominated_features"] = kept

        detail = (f"FeatureFilter: 保留 {len(kept)} / 剔除 {len(removed)} 个特征。"
                  + (f" 剔除: {', '.join(r['name'] + ':' + r['reason'] for r in removed[:10])}"
                     if removed else ""))
        return Outcome(
            updated_metrics={"kept_features": kept, "removed_features": removed},
            diagnostic_flags={"feature_filtered": True},
            feature_count_delta=len(kept) - len(candidates),
            detail=detail,
        )