"""Data Select 专家（FR-1，LLM）。

根据漂移信号生成 cohort DSL（结构化 JSON），交 `data.cohort` 解释执行得到新训练集；
绝不产出裸 SQL。LLM 失败时回退到默认 spec（不与非法动作一同下发）。
"""
from __future__ import annotations

from src.acrm.agents.base import Specialist
from src.acrm.types import Outcome, GuardrailViolation
from src.acrm.data import cohort
from src.acrm.llm.client import extract_json
from src.acrm.llm import prompts


def parse_cohort_spec(data, fallback: dict = None) -> dict:
    """把 LLM JSON 输出规范化为 cohort spec（纯函数，可单测）。

    只保留 obs_window / perf_window / cohort_filter 三个字段；无效/缺失时回退 fallback。
    obs_window 单位为「天」；perf_window 单位为「月」，若疑似按天给（>60）自动折算月。
    """
    fallback = fallback or {}
    if not isinstance(data, dict):
        return dict(fallback)

    def _int_or(k, default):
        v = data.get(k, fallback.get(k))
        if v is None:
            return None
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    spec = {"obs_window": _int_or("obs_window", fallback.get("obs_window"))}

    perf = _int_or("perf_window", fallback.get("perf_window"))
    if perf is not None:
        if perf > 60:  # 疑似按天给，折算为月
            perf = int(round(perf / 30.4375))
        perf = max(0, min(perf, 48))  # clamp 到 [0, 48] 个月
    spec["perf_window"] = perf

    cf = data.get("cohort_filter", fallback.get("cohort_filter"))
    if isinstance(cf, dict) and cf.get("op") is not None:
        spec["cohort_filter"] = cf
    elif cf is None:
        spec["cohort_filter"] = None
    else:
        spec["cohort_filter"] = fallback.get("cohort_filter")
    return spec


class DataSelectAgent(Specialist):
    """FR-1：用 LLM 生成 cohort DSL，解释执行，更新 context['train_df']。"""

    def execute(self, context: dict) -> Outcome:
        cfg = context["cfg"]
        state = context.get("state")
        pool_df = context["pool_df"]
        cutoff = context["cutoff"]

        # 兼容：若 config 显式给出 spec（回放/单测），作为 hint 采用；
        # 生产流程（HR-2）由本专家依据 typed input（漂移诊断 + 业务约束）自行决定产物。
        config = context.get("config", {}) or {}
        drift_signal = context.get("drift_signal")
        business_constraints = context.get("business_constraints")
        if any(k in config for k in ("obs_window", "perf_window", "cohort_filter")):
            data = config
        else:
            try:
                raw = self._llm().chat([
                    {"role": "system", "content": prompts.data_select_system(cfg)},
                    {"role": "user",
                     "content": prompts.data_select_user(state, drift_signal, business_constraints)},
                ])
                data = extract_json(raw) if raw else None
            except Exception:
                data = None
        # 回退：保持 obs_window 为当前窗口长度（等价不改），perf_window 保留默认
        fallback = context.get("cohort_spec") or {
            "obs_window": int(getattr(state, "obs_window", 90) or 90),
            "perf_window": None, "cohort_filter": None,
        }
        spec = parse_cohort_spec(data, fallback)

        old_df = context.get("train_df", pool_df)
        old_size = len(old_df)
        try:
            new_df = cohort.interpret(spec, pool_df, cutoff,
                                      max_obs_window_days=cfg.max_obs_window_days)
        except GuardrailViolation:
            # 理论上 fusion 已拦截；这里兜底，保持上一个 cohort
            new_df = old_df
            spec = context.get("cohort_spec") or fallback
        except Exception:
            new_df = old_df
            spec = context.get("cohort_spec") or fallback

        if len(new_df) == 0:
            # 空 cohort 不合法（护栏 MIN_SAMPLE 会拦，但先回退避免下游训练崩溃）
            new_df = old_df
            spec = context.get("cohort_spec") or fallback
        else:
            # 最小样本护栏：好/坏样本低于下限的新 cohort 直接拒绝，避免把可用训练集砍废。
            if "y" in new_df.columns:
                good = int((new_df["y"] == 0).sum())
                bad = int((new_df["y"] == 1).sum())
                if good < cfg.min_sample_per_segment or bad < cfg.min_sample_per_segment:
                    new_df = old_df
                    spec = context.get("cohort_spec") or fallback

        context["train_df"] = new_df
        context["cohort_spec"] = spec

        delta = len(new_df) - old_size
        detail = (f"New cohort size: {len(new_df)} (Δ={delta:+d}). "
                  f"spec={spec}.")
        return Outcome(
            updated_metrics={"cohort_size": len(new_df), "cohort_spec": spec},
            diagnostic_flags={"cohort_updated": True},
            sample_size_delta=delta,
            detail=detail,
        )