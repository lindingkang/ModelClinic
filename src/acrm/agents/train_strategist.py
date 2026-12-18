"""Train Strategist 专家（FR-4，LLM）。

根据评估反馈产出**语义级**训练意图（strategy），由底层 solver 映射到具体 LightGBM 超参；
LLM 不直接吐数值。产出后训练并触发指标刷新。
"""
from __future__ import annotations

from src.acrm.agents.base import Specialist
from src.acrm.types import Outcome, to_dict
from src.acrm.models import solver, lgbm
from src.acrm.llm.client import extract_json
from src.acrm.llm import prompts


def parse_strategy(data, fallback: str = "base") -> str:
    """规范化 LLM 输出的语义策略（纯函数，可单测）。未识别回退 base。"""
    if isinstance(data, dict):
        v = data.get("strategy", fallback)
    else:
        v = data if data else fallback
    v = str(v).strip().lower()
    return v if v in solver.supported_intents() else "base"


class TrainStrategistAgent(Specialist):
    """FR-4：产出语义策略 -> 训练模型 -> 刷新 MetricReport。"""

    def execute(self, context: dict) -> Outcome:
        state = context.get("state")
        config = context.get("config", {}) or {}
        feedback = context.get("feedback", "")

        if config.get("strategy"):
            # orchestrator 已给定语义意图，直接采用（省一次 LLM）
            strategy = parse_strategy({"strategy": config["strategy"]})
        else:
            try:
                raw = self._llm().chat([
                    {"role": "system", "content": prompts.train_strategist_system()},
                    {"role": "user", "content": prompts.train_strategist_user(state, feedback)},
                ])
                strategy = parse_strategy(extract_json(raw))
            except Exception:
                strategy = "base"

        context["strategy"] = strategy

        train_df = context["train_df"]
        oot_df = context["oot_df"]
        feature_cols = context.get("feature_cols", []) or []
        if not feature_cols:
            feature_cols = context.get("catalog_features", []) or []
            context["feature_cols"] = feature_cols

        model, info = lgbm.train(train_df, feature_cols, "y",
                                 valid_df=context.get("valid_df"), strategy=strategy)
        context["model"] = model

        from src.acrm.agents.model_eval import compute_metrics
        report = compute_metrics(model, train_df, oot_df, feature_cols)
        if context.get("valid_df") is not None:
            report.sample_sizes["valid"] = len(context["valid_df"])
        context["report"] = report

        detail = (f"TrainStrategist: strategy={strategy}. "
                  f"KS_train={report.ks_train:.3f}, KS_oot={report.ks_oot:.3f}, "
                  f"PSI={report.psi_oot:.3f}, Gap={report.gap:.3f}.")
        return Outcome(
            updated_metrics=to_dict(report),
            diagnostic_flags={"trained": True, "train_ks": info.get("train_ks"),
                             "valid_ks": info.get("valid_ks")},
            detail=detail,
        )