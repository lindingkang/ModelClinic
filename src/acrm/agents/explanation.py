"""Explanation 专家（FR-6，LLM）。

把 ModelEval 的结构化报告提炼成自然语言状态 s_t（只输出 s_t，不输出完整三元组）。
用于闭合 Orchestrator 下一轮要读的感知回路；成本敏感时可由 orchestrator 跳过。
"""
from __future__ import annotations

from src.acrm.agents.base import Specialist
from src.acrm.types import Outcome
from src.acrm.llm import prompts


class ExplanationAgent(Specialist):
    """FR-6：报告 -> 自然语言 s_t。"""

    def execute(self, context: dict) -> Outcome:
        report = context.get("report")
        shap = context.get("shap")
        if report is None:
            summary = "无可用指标报告。"
        else:
            try:
                raw = self._llm().chat([
                    {"role": "system", "content": prompts.explanation_system()},
                    {"role": "user", "content": prompts.explanation_user(report, shap)},
                ])
                summary = raw.strip()
            except Exception:
                summary = (
                    f"KS_train={report.ks_train:.3f}, KS_oot={report.ks_oot:.3f}, "
                    f"PSI={report.psi_oot:.3f}, Gap={report.gap:.3f}。"
                )

        context["nl_summary"] = summary
        return Outcome(
            updated_metrics={},
            diagnostic_flags={"explained": True},
            detail=summary,
        )