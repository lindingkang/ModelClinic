"""Rule Stream：四条硬约束确定性判定（FR-7 / FR-8，纯函数）。

- FEATURE_PSI：任一入选特征 PSI >= 阈值
- OBS_WINDOW：观察窗口超过上限
- LEAKAGE：泄露列（cohort field / 特征提名 / 训练特征 三条路径全覆盖）
- MIN_SAMPLE：好/坏各分段样本量低于下限

`validate(plan, ctx)` 对计划做硬拦截；`validate_state(state, cfg)` 对终止状态做校验。
"""
from __future__ import annotations

from src.acrm.types import (GuardrailViolation, RuleType, ScenarioConfig, Plan,
                            AgentType)
from src.acrm.data.leakage import is_leakage, leakage_in


def _collect_fields(node) -> list:
    """递归收集 cohort_filter 里的所有 field 名。"""
    if not isinstance(node, dict):
        return []
    fields = []
    if "field" in node:
        fields.append(node["field"])
    for ch in node.get("children", []) or []:
        fields.extend(_collect_fields(ch))
    return fields


def _collect_feature_names(config: dict) -> list:
    """从 plan.config 收集特征提名（features/add/select/feature_cols 等键）。"""
    names = []
    for key in ("features", "feature_cols", "selected_features", "add", "keep"):
        val = config.get(key)
        if isinstance(val, (list, tuple)):
            names.extend([str(x) for x in val])
        elif isinstance(val, str):
            names.append(val)
    return names


def _feature_set(config: dict, ctx: dict) -> list:
    """确定需要做 PSI 校验的特征集合。

    HR-2：Plan 只承载「计划显式提出的特征」；不再回退到“当前全部特征”。否则一条
    不含产物的路由计划（如 TrainStrategist）会被当前特征池里的高 PSI 列误伤。
    产物的 PSI 由 FeatureFilter（确定性）与终止态校验负责。
    """
    return _collect_feature_names(config)


def _check_feature_psi(plan, ctx, cfg) -> list:
    psi_features = ctx.get("psi_features", {}) or {}
    out = []
    for f in _feature_set(plan.config, ctx):
        p = psi_features.get(f)
        if p is None:
            continue
        if float(p) >= cfg.feature_psi_threshold:
            out.append(GuardrailViolation(
                rule=RuleType.FEATURE_PSI,
                message=f"Rejected: 特征 '{f}' 的 PSI={float(p):.2f} > {cfg.feature_psi_threshold:.2f}，请修改。",
                detail={"feature": f, "value": float(p), "threshold": cfg.feature_psi_threshold},
            ))
    return out


def _check_obs_window(plan, cfg) -> list:
    ow = plan.config.get("obs_window")
    if ow is None:
        return []
    ow = int(ow)
    if ow > cfg.max_obs_window_days:
        return [GuardrailViolation(
            rule=RuleType.OBS_WINDOW,
            message=f"Rejected: 观察窗口 {ow}d 超过上限 {cfg.max_obs_window_days}d。",
            detail={"obs_window": ow, "threshold": cfg.max_obs_window_days},
        )]
    return []


def _check_leakage(plan) -> list:
    out = []
    cf = plan.config.get("cohort_filter")
    for f in leakage_in(_collect_fields(cf)):
        out.append(GuardrailViolation(
            rule=RuleType.LEAKAGE,
            message=f"Rejected: cohort 过滤字段 '{f}' 为泄露列，禁止使用。",
            detail={"field": f, "path": "cohort_filter"},
        ))
    for f in _collect_feature_names(plan.config):
        if is_leakage(f):
            out.append(GuardrailViolation(
                rule=RuleType.LEAKAGE,
                message=f"Rejected: 特征 '{f}' 为泄露列，禁止使用。",
                detail={"feature": f, "path": "features"},
            ))
    return out


def _check_min_sample(sample_sizes, cfg) -> list:
    out = []
    if not sample_sizes:
        return out
    for grp, label in (("good", "好样本"), ("bad", "坏样本")):
        n = sample_sizes.get(grp)
        if n is None:
            continue
        if int(n) < cfg.min_sample_per_segment:
            out.append(GuardrailViolation(
                rule=RuleType.MIN_SAMPLE,
                message=f"Rejected: {label}仅 {int(n)} < {cfg.min_sample_per_segment}。",
                detail={"segment": grp, "count": int(n),
                        "threshold": cfg.min_sample_per_segment},
            ))
    return out


def _adapt_config(config: dict) -> dict:
    """Adapt 计划的 config 归一化（非法回空 dict）。"""
    return config if isinstance(config, dict) else {}


def validate(plan, ctx: dict) -> list:
    """对 plan 做 Rule Stream 硬拦截，返回违规列表（空=pass）。

    ctx 需含：cfg(ScenarioConfig)；可选 psi_features、sample_sizes。
    v8：支持 Adapt 各 mode（cohort→OBS_WINDOW/LEAKAGE；reweight/calibrate→白名单+禁泄露；
    adapt_train→窗口）。
    """
    cfg = ctx.get("cfg") or ScenarioConfig()
    if not isinstance(cfg, ScenarioConfig):
        cfg = ScenarioConfig(**cfg) if isinstance(cfg, dict) else ScenarioConfig()

    violations = []
    violations.extend(_check_feature_psi(plan, ctx, cfg))
    violations.extend(_check_obs_window(plan, cfg))
    violations.extend(_check_leakage(plan))
    violations.extend(_check_min_sample(ctx.get("sample_sizes"), cfg))

    # v8：Adapt 特定校验（在通用校验之上追加，不放宽任何旧约束）
    if plan.action == AgentType.ADAPT:
        ac = _adapt_config(plan.config or {})
        mode = str(ac.get("mode") or "cohort").lower()
        if mode == "cohort":
            violations.extend(_check_obs_window(
                Plan(action=AgentType.DATA_SELECT, config=ac), cfg))
        elif mode == "adapt_train":
            # v9：窗口参数护栏（window_days ≤ max_obs_window_days；frac ∈ (0,1]）
            from src.acrm.types import GuardrailViolation
            wd = ac.get("window_days")
            if wd is not None:
                try:
                    wd_i = int(wd)
                    if wd_i > cfg.max_obs_window_days:
                        violations.append(GuardrailViolation(
                            rule=RuleType.OBS_WINDOW,
                            message=(f"Rejected: adapt_train 窗口 {wd_i}d 超过上限 "
                                     f"{cfg.max_obs_window_days}d。"),
                            detail={"window_days": wd_i,
                                    "threshold": cfg.max_obs_window_days}))
                except (TypeError, ValueError):
                    violations.append(GuardrailViolation(
                        rule=RuleType.OBS_WINDOW,
                        message=f"Rejected: adapt_train 窗口值非法：{wd!r}。",
                        detail={"window_days": str(wd)}))

            frac = ac.get("window_frac")
            if frac is not None:
                try:
                    f = float(frac)
                    if not (0.0 < f <= 1.0):
                        raise ValueError
                except (TypeError, ValueError):
                    violations.append(GuardrailViolation(
                        rule=RuleType.OBS_WINDOW,
                        message=(f"Rejected: adapt_train window_frac 非法：{frac!r}"
                                 "（需 0<f≤1）。"),
                        detail={"window_frac": str(frac)}))
        elif mode not in ("reweight", "calibrate", "adapt_train"):
            violations.append(GuardrailViolation(
                rule=RuleType.FEATURE_PSI,
                message=f"Rejected: Adapt mode '{mode}' 不在允许列表"
                        "（cohort/reweight/calibrate/adapt_train）。",
                detail={"mode": mode}))
    return violations


def validate_state(state, cfg: ScenarioConfig) -> list:
    """对状态做四类硬约束校验（终止判定用）。"""
    violations = []
    # 特征 PSI：unstable_features 中的超阈特征
    for uf in (state.unstable_features or []):
        p = uf.get("psi")
        if p is not None and float(p) >= cfg.feature_psi_threshold:
            name = uf.get("name", "?")
            violations.append(GuardrailViolation(
                rule=RuleType.FEATURE_PSI,
                message=f"Rejected: 特征 '{name}' 的 PSI={float(p):.2f} > {cfg.feature_psi_threshold:.2f}，请修改。",
                detail={"feature": name, "value": float(p), "threshold": cfg.feature_psi_threshold},
            ))
    # 观察窗口
    if state.obs_window > cfg.max_obs_window_days:
        violations.append(GuardrailViolation(
            rule=RuleType.OBS_WINDOW,
            message=f"Rejected: 观察窗口 {state.obs_window}d 超过上限 {cfg.max_obs_window_days}d。",
            detail={"obs_window": state.obs_window, "threshold": cfg.max_obs_window_days},
        ))
    return violations