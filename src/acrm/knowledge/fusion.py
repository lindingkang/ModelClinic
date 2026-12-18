"""Stream Fusion：generate-then-validate（FR-12，TRD §4.7(4)）。

生成候选行动计划 → Rule Stream 确定性校验 → 违规带明确报错 re-prompt（上限 REPROMPT_MAX）
→ 仍失败抛 FusionFailed（转审计 + 终止/转人工）。

Full 档的 best-of-N（`knowledge.alignment.select_best`，no-DPO surrogate）也在此级联：
从 ctx 读 `use_best_of_n` / `best_of_n` 开关；orchestrator_fn 可返回 `Plan` 或 `(Plan, score)`，
有评分时按复合评分选优，否则取首个校验通过的候选。
"""
from __future__ import annotations

from config import settings
from src.acrm.types import Plan, ScenarioConfig
from src.acrm.knowledge import rules
from src.acrm.knowledge import alignment


class FusionFailed(Exception):
    """generate-then-validate 超出 re-prompt 上限仍无法生成合规计划。"""

    def __init__(self, violations: list):
        self.violations = list(violations or [])
        msgs = "; ".join(self._msg(v) for v in self.violations) or "未知规则违规"
        super().__init__(f"FusionFailed: {msgs}")

    @staticmethod
    def _msg(v) -> str:
        return getattr(v, "message", None) or str(v)


def generate_then_validate(state, ctx: dict, orchestrator_fn) -> Plan:
    """生成后验证主协议。

    参数:
        state: 当前状态 s_{t-1}。
        ctx: 需含 `cfg`(ScenarioConfig)；可选 `best_of_n`、`use_best_of_n`。
        orchestrator_fn(state, retry_msgs) -> Plan | (Plan, score)：
            由 Orchestrator 提供，负责组装三流 prompt 并调用 LLM 生成候选。

    返回: 通过校验的 Plan（best-of-N 时可能带 score）。
    """
    cfg = ctx.get("cfg") or ScenarioConfig()
    if not isinstance(cfg, ScenarioConfig):
        cfg = ScenarioConfig(**cfg) if isinstance(cfg, dict) else ScenarioConfig()

    best_of_n = int(ctx.get("best_of_n", getattr(cfg, "best_of_n", 1) or 1))
    use_best_of_n = bool(ctx.get("use_best_of_n", best_of_n > 1))
    n_candidates = best_of_n if use_best_of_n else 1

    retry_msgs = []
    last_violations = []

    for attempt in range(1, settings.REPROMPT_MAX + 1):
        plans, scores = [], []
        for _ in range(n_candidates):
            try:
                result = orchestrator_fn(state, retry_msgs)
            except FusionFailed:
                raise
            except Exception as e:  # 例如 LLM 输出非 JSON / 未知 action，视为可重试
                err = str(e) or "LLM 输出无法解析为合法 JSON，请严格按 schema 输出。"
                retry_msgs = [err]
                last_violations = [err]
                break
            if isinstance(result, tuple):
                plan, sc = result
            else:
                plan, sc = result, None
            plans.append(plan)
            scores.append(sc)

        valid_plans, valid_scores = [], []
        for i, p in enumerate(plans):
            violations = rules.validate(p, ctx)
            if violations:
                last_violations = violations
            else:
                valid_plans.append(p)
                valid_scores.append(scores[i])

        if valid_plans:
            if use_best_of_n and all(s is not None for s in valid_scores):
                best = alignment.select_best(valid_plans, valid_scores)
                best.score = max(valid_scores)
                return best
            chosen = valid_plans[0]
            if valid_scores and valid_scores[0] is not None:
                chosen.score = valid_scores[0]
            return chosen

        # 全部违规：把报错回填，重试
        retry_msgs = [FusionFailed._msg(v) for v in last_violations]

    raise FusionFailed(last_violations)