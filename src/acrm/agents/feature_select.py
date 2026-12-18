"""Feature Select 专家（FR-2，LLM）。

从 feature catalog 提名候选特征（只能选/筛，不造；禁泄露列）。输出 JSON 候选清单。
"""
from __future__ import annotations

from config import settings
from src.acrm.agents.base import Specialist
from src.acrm.types import Outcome
from src.acrm.data.leakage import is_leakage
from src.acrm.llm.client import extract_json
from src.acrm.llm import prompts


def parse_feature_list(data, catalog_features, min_keep: int = 1) -> list:
    """把 LLM JSON 规范化为候选特征清单（纯函数，可单测）。

    - 只保留 catalog 内存在的列名；剔除泄露列；去重且保持顺序。
    - 若结果为空，回退到 catalog 前 `min_keep` 个可用列（确定性兜底，避免空特征集）。
    """
    catalog = list(catalog_features or [])
    if not isinstance(data, dict):
        return catalog[:max(1, min_keep)]

    raw = data.get("features")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return catalog[:max(1, min_keep)]

    seen, out = set(), []
    for name in raw:
        n = str(name).strip()
        if not n or n in seen:
            continue
        if n not in catalog:
            continue
        if is_leakage(n):
            continue
        seen.add(n)
        out.append(n)

    if out:
        return out
    return catalog[:max(1, min_keep)]


def ensure_min_features(feats, prev, catalog, min_features: int) -> list:
    """确保候选集至少 min_features 个（纯函数，可单测）。

    优先保留 LLM 提名 + 上一个可用特征集（避免把已工作的特征集推倒重来），
    不足再从 catalog 顺序补齐；始终剔除泄露列与非 catalog 列。
    """
    catalog = list(catalog or [])
    catalog_set = set(catalog)
    merged = []
    for f in list(feats or []) + list(prev or []):
        if f in catalog_set and f not in merged and not is_leakage(f):
            merged.append(f)
    if len(merged) < min_features:
        for f in catalog:
            if len(merged) >= min_features:
                break
            if f not in merged and not is_leakage(f):
                merged.append(f)
    return merged


class FeatureSelectAgent(Specialist):
    """FR-2：从 catalog 提名候选特征，写入 context['nominated_features']。"""

    def execute(self, context: dict) -> Outcome:
        state = context.get("state")
        catalog_features = list(context.get("catalog_features", []) or [])
        config = context.get("config", {}) or {}
        # 兼容：config 显式给出 features 时作为 hint；生产流程由本专家按 biz req 自行提名（HR-2/HR-3）。
        pre_conf = config.get("features")
        biz_req = context.get("biz_req")
        prev = [f for f in (context.get("feature_cols") or catalog_features)
                if f in set(catalog_features)]
        min_features = int(getattr(context.get("cfg"), "feature_select_min",
                                   settings.FEATURE_SELECT_MIN)
                           or settings.FEATURE_SELECT_MIN)

        if isinstance(pre_conf, (list, tuple)) and pre_conf:
            feats = parse_feature_list({"features": list(pre_conf)}, catalog_features)
        else:
            try:
                raw = self._llm().chat([
                    {"role": "system", "content": prompts.feature_select_system()},
                    {"role": "user",
                     "content": prompts.feature_select_user(state, catalog_features, biz_req)},
                ])
                parsed = parse_feature_list(extract_json(raw), catalog_features)
            except Exception:
                parsed = []
            # 防欠拟合：LLM 输出不可解析/过少时，沿用上一个可用特征集并补足到 min_features。
            feats = ensure_min_features(parsed, prev, catalog_features, min_features)

        context["nominated_features"] = feats
        # 提名即落地为当前特征集（供后续 FeatureFilter/TrainStrategist 使用，避免空转）
        context["feature_cols"] = feats
        old = len(context.get("feature_cols", []) or [])
        detail = f"FeatureSelect: 提名 {len(feats)} 个候选特征。"
        return Outcome(
            updated_metrics={"nominated_features": feats},
            diagnostic_flags={"feature_selected": True},
            feature_count_delta=len(feats) - old,
            detail=detail,
        )