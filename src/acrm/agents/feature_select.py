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


def parse_feature_delta(data, current, catalog):
    """解析增量 JSON `{drop, add}` → (新特征集, 规范化后的 delta)。

    - drop 只能来自 current；add 只能来自 catalog 且不在 current；均剔除泄露列。
    - 非 dict / 字段缺失 → 不做改动（返回 current）。
    """
    current = list(current or [])
    catalog_set = set(catalog or [])
    current_set = set(current)
    if not isinstance(data, dict):
        return current, {"drop": [], "add": []}

    def _as_list(v):
        if isinstance(v, str):
            return [v]
        if isinstance(v, (list, tuple)):
            return list(v)
        return []

    drop, seen = [], set()
    for n in _as_list(data.get("drop")):
        n = str(n).strip()
        if n and n in current_set and n not in seen and not is_leakage(n):
            seen.add(n)
            drop.append(n)
    add = []
    for n in _as_list(data.get("add")):
        n = str(n).strip()
        if (n and n in catalog_set and n not in current_set
                and n not in seen and not is_leakage(n)):
            seen.add(n)
            add.append(n)

    drop_set = set(drop)
    new = [f for f in current if f not in drop_set] + add
    return new, {"drop": drop, "add": add}


def deterministic_shortlist(current, shap, max_features: int, min_features: int):
    """LLM 不可用时的确定性兜底：按 mean|SHAP| 保留至多 max_features 个。

    仅当当前特征数超过上限时生效；保持原顺序输出，并返回被移除列表。
    """
    feats = list(current or [])
    keep_n = max(int(min_features), int(max_features))
    if not feats or not shap or len(feats) <= keep_n:
        return feats, {"drop": [], "add": []}
    ranked = sorted(feats, key=lambda f: -float((shap.get(f) or {}).get("mean_abs", 0.0)))
    keep = set(ranked[:keep_n])
    new = [f for f in feats if f in keep]
    dropped = [f for f in feats if f not in keep]
    return new, {"drop": dropped, "add": []}


def prefilter_features(feature_cols, train_df, eval_df, psi_threshold: float,
                       iv_weak_threshold: float = 0.0):
    """v8：确定性 PSI/IV 预筛（吸收原 FeatureFilter，FeatureSelect 前置步骤）。

    返回 (kept, removed)；removed 为 [{name, psi, iv, reason}]，reason ∈ {PSI, IV, MISSING}。
    eval_df 为 validation 集（决策口径，禁止用 test）。任一输入缺失 → 原样保留（no-op）。
    """
    from src.acrm.metrics import psi as psi_fn, iv as iv_fn
    feats = list(feature_cols or [])
    if train_df is None or eval_df is None or not feats:
        return feats, []
    kept, removed = [], []
    for f in feats:
        if f not in train_df.columns or f not in eval_df.columns:
            removed.append({"name": f, "psi": None, "iv": None, "reason": "MISSING"})
            continue
        p = float(psi_fn(train_df[f], eval_df[f]))
        v = float(iv_fn(train_df[f], train_df["y"]))
        if p >= psi_threshold:
            removed.append({"name": f, "psi": p, "iv": v, "reason": "PSI"})
        elif iv_weak_threshold > 0 and v < iv_weak_threshold:
            removed.append({"name": f, "psi": p, "iv": v, "reason": "IV"})
        else:
            kept.append(f)
    return kept, removed


class FeatureSelectAgent(Specialist):
    """FR-2：从 catalog 提名候选特征，写入 context['nominated_features']。"""

    def execute(self, context: dict) -> Outcome:
        state = context.get("state")
        catalog_features = list(context.get("catalog_features", []) or [])
        catalog_set = set(catalog_features)
        config = context.get("config", {}) or {}
        # 当前模型实际使用的特征 = 上一个可用特征集（第 1 轮为整个 catalog）。
        current = [f for f in (context.get("feature_cols") or catalog_features)
                   if f in catalog_set]
        current_before = list(current)
        shap = context.get("shap") or {}
        biz_req = context.get("biz_req")
        min_features = int(getattr(context.get("cfg"), "feature_select_min",
                                   settings.FEATURE_SELECT_MIN)
                           or settings.FEATURE_SELECT_MIN)

        max_features = int(getattr(settings, "FEATURE_SELECT_MAX", 60) or 60)
        # v8：前置确定性 PSI/IV 预筛（吸收原 FeatureFilter；默认开，FEATURE_PREFILTER=0 关）。
        # config["mode"]=="prefilter"（旧 FeatureFilter 的 canonical 映射）→ 仅预筛、不调 LLM。
        prefilter_only = str(config.get("mode") or "") == "prefilter"
        prefilter_removed = []
        prefilter_info = {"enabled": False, "removed": []}
        if getattr(settings, "FEATURE_PREFILTER", True) and not config.get("features"):
            eval_df = context.get("val_df")
            if eval_df is None:
                eval_df = context.get("oot_df")
            kept, prefilter_removed = prefilter_features(
                current, context.get("train_df"), eval_df,
                psi_threshold=float(getattr(context.get("cfg"), "feature_psi_threshold",
                                            0.25)),
                iv_weak_threshold=float(getattr(context.get("cfg"), "iv_weak_threshold",
                                                0.0)),
            )
            if kept:
                current = kept
                shap = {f: v for f, v in (shap or {}).items() if f in set(kept)}
            prefilter_info = {"enabled": True, "removed": list(prefilter_removed)}
        context["prefilter"] = prefilter_info

        # 兼容：config 显式给出 features 时作为「全量指定」hint。
        pre_conf = config.get("features")
        if isinstance(pre_conf, (list, tuple)) and pre_conf:
            feats = parse_feature_list({"features": list(pre_conf)}, catalog_features)
            delta = {"drop": [], "add": []}
        elif prefilter_only:
            feats = list(current)
            delta = {"drop": [str(r["name"]) for r in prefilter_removed], "add": []}
        else:
            # 推理模型在 183 维大提示词下会把 token 预算耗在 reasoning 上（空 content）。
            # 先用 |SHAP| 确定性截断到候选池上限，再让 LLM 在小池内做增删。
            pool, pre_delta = deterministic_shortlist(
                current, shap, max_features, min_features)
            try:
                raw = self._llm().chat([
                    {"role": "system", "content": prompts.feature_select_system()},
                    {"role": "user",
                     "content": prompts.feature_select_user(
                         state, catalog_features, biz_req,
                         current_features=pool, shap=shap)},
                ])
                feats, delta = parse_feature_delta(
                    extract_json(raw), pool, catalog_features)
            except Exception:
                # LLM 空 content / 解析失败 → 保留确定性候选池（仍会真正降维）。
                feats, delta = list(pool), {"drop": [], "add": []}
            # 合并「确定性预筛 + 预截断」与「LLM 增量」，审计完整 drop/add。
            delta = {"drop": ([str(r["name"]) for r in prefilter_removed]
                              + list(pre_delta["drop"]) + list(delta["drop"])),
                     "add": list(delta["add"])}

        # 防欠拟合：仅在低于下限时，从「未被 drop 的 catalog」确定性补齐（预筛只读模式除外）。
        allowed = [f for f in catalog_features if f not in set(delta["drop"])]
        if not prefilter_only:
            feats = ensure_min_features(feats, [], allowed, min_features)

        context["nominated_features"] = feats
        context["feature_cols"] = feats
        tag = "FeatureSelect(prefilter)" if prefilter_only else "FeatureSelect"
        detail = (f"{tag}: 移除 {len(delta['drop'])} / 新增 {len(delta['add'])} "
                  f"→ 现 {len(feats)} 个特征。")
        return Outcome(
            updated_metrics={"nominated_features": feats,
                             "dropped_features": delta["drop"],
                             "added_features": delta["add"]},
            diagnostic_flags={"feature_selected": True,
                              "prefilter_only": prefilter_only},
            feature_count_delta=len(feats) - len(current_before),
            detail=detail,
        )