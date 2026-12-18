"""轨迹序列化与落盘（FR-15，对齐论文 Appendix E.4）。

serialize_trajectory 是 Retrieval few-shot 与 audit 的唯一格式来源（单一实现）。
"""
from __future__ import annotations

import json

from src.acrm.types import (Trajectory, Step, State, Action, Outcome, AgentType,
                             DriftTrigger, TrajectoryResult, to_dict)


def _coerce_agent(value) -> AgentType:
    """把落盘/回读的 agent 字符串还原为 AgentType（HR-4 暖机回读需要 .value）。"""
    if isinstance(value, AgentType):
        return value
    try:
        return AgentType(value)
    except (ValueError, TypeError):
        return AgentType.TERMINATE


def _fmt_unstable(features: list) -> str:
    if not features:
        return "none"
    parts = []
    for f in features[:3]:
        name = f.get("name", "?") if isinstance(f, dict) else str(f)
        psi = f.get("psi") if isinstance(f, dict) else None
        parts.append(f"{name}" + (f"(PSI={psi:.2f})" if psi is not None else ""))
    return ", ".join(parts)


def serialize_trajectory(traj: Trajectory) -> str:
    """把轨迹序列化成 E.4 格式的文本（Retrieval few-shot / audit 唯一来源）。"""
    lines = [f"[SCENARIO] {traj.scenario_id}"]
    tr = traj.trigger
    delta = tr.delta
    lines.append(
        f"[DRIFT_TRIGGER] KS dropped from {tr.ks_base:.3f} to {tr.ks_trigger:.3f} "
        f"(delta={delta:+.3f}). PSI={tr.psi_trigger:.2f}. Date: {tr.date}."
    )
    for step in traj.steps:
        s: State = step.state
        a: Action = step.action
        o: Outcome = step.outcome
        lines.append(f"[ROUND {step.round}]")
        lines.append(
            f"<STATE> KS={s.ks_oot:.3f}, PSI={s.psi_oot:.2f}, "
            f"Top unstable features: {_fmt_unstable(s.unstable_features)}. "
            f"Observation window: {s.obs_window}d. Cohort size: {s.cohort_size}."
        )
        lines.append(f"<ACTION> {a.agent.value}({_fmt_action_config(a)})")
        lines.append(f"<OUTCOME> {o.detail}")
    lines.append(f"[RESULT] {traj.result.value}")
    return "\n".join(lines)


def _fmt_action_config(a: Action) -> str:
    intent = getattr(a, "intent", "") or ""
    cfg = a.config or {}
    parts = []
    if intent:
        parts.append(f"intent={intent}")
    for k, v in cfg.items():
        parts.append(f"{k}={v}")
    return ",".join(parts)


def trajectory_to_dict(traj: Trajectory) -> dict:
    return to_dict(traj)


def save_trajectory(traj: Trajectory, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(trajectory_to_dict(traj), f, ensure_ascii=False, indent=2, default=str)


def load_trajectory(path) -> Trajectory:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return _from_dict(d)


def _from_dict(d: dict) -> Trajectory:
    tr = d.get("trigger", {})
    trigger = DriftTrigger(
        ks_base=tr.get("ks_base", 0.0), ks_trigger=tr.get("ks_trigger", 0.0),
        delta=tr.get("delta", 0.0), psi_trigger=tr.get("psi_trigger", 0.0),
        date=tr.get("date", ""),
    )
    steps = []
    for sd in d.get("steps", []):
        st = sd.get("state", {})
        state = State(
            round=int(sd.get("round", 0) or 0),
            ks_train=st.get("ks_train", 0.0), ks_oot=st.get("ks_oot", 0.0),
            psi_oot=st.get("psi_oot", 0.0), gap=st.get("gap", 0.0),
            unstable_features=st.get("unstable_features", []) or [],
            obs_window=int(st.get("obs_window", 0) or 0),
            cohort_size=int(st.get("cohort_size", 0) or 0),
            feature_count=int(st.get("feature_count", 0) or 0),
            flags=st.get("flags", {}) or {},
        )
        act = sd.get("action", {})
        action = Action(
            agent=_coerce_agent(act.get("agent", "Terminate")),
            intent=act.get("intent", ""),
            config=act.get("config", {}) or {},
            raw=act.get("raw"),
        )
        od = sd.get("outcome", {})
        outcome = Outcome(
            updated_metrics=od.get("updated_metrics", {}) or {},
            diagnostic_flags=od.get("diagnostic_flags", {}) or {},
            sample_size_delta=int(od.get("sample_size_delta", 0) or 0),
            feature_count_delta=int(od.get("feature_count_delta", 0) or 0),
            detail=od.get("detail", ""),
        )
        steps.append(Step(round=state.round, state=state, action=action, outcome=outcome))

    return Trajectory(
        scenario_id=d.get("scenario_id", ""),
        trigger=trigger,
        steps=steps,
        result=TrajectoryResult(d.get("result", "TMAX_EXCEEDED")),
    )