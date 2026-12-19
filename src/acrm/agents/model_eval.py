"""Model Eval 专家（FR-5，确定性纯函数，不用 LLM）。

把 model 在各集上的打分 + 标签聚合为结构化 MetricReport（含逐特征 PSI/IV、样本量)。
"""
from __future__ import annotations

from src.acrm.agents.base import Specialist
from src.acrm.types import Outcome, MetricReport
from src.acrm.metrics import build_metric_report, psi_features
from src.acrm.metrics.iv import iv
from src.acrm.models import lgbm


def compute_metrics(model, train_df, oot_df, feature_cols, y_col: str = "y") -> MetricReport:
    """确定性聚合：训练/OOT 打分 -> MetricReport（纯函数，model 为已训练 LightGBM）。"""
    train_scores = lgbm.predict(model, train_df, feature_cols)
    oot_scores = lgbm.predict(model, oot_df, feature_cols)

    pf = psi_features(train_df[feature_cols], oot_df[feature_cols]) if feature_cols else {}
    ivf = {f: iv(train_df[f], train_df[y_col]) for f in feature_cols}

    sample_sizes = {
        "train": len(train_df),
        "oot": len(oot_df),
        "good": int((train_df[y_col] == 0).sum()),
        "bad": int((train_df[y_col] == 1).sum()),
    }
    return build_metric_report(
        train_scores, train_df[y_col].values,
        oot_scores, oot_df[y_col].values,
        psi_features=pf, iv_features=ivf, sample_sizes=sample_sizes,
    )


def compute_eval_report(model, train_df, eval_df, feature_cols,
                        eval_name: str = "val", y_col: str = "y") -> MetricReport:
    """v8：在指定评估集（validation/test）上打分并填充双口径字段。

    - eval_name="val"：`ks_val/auc_val/psi_val` 填充；`ks_oot` 保持为该集 KS
      （运行期 legacy 别名，TRD_v8 §4.4）。
    - eval_name="test"：`ks_test/auc_test/psi_test` 填充；`ks_oot` 同步覆盖为
      test KS（仅 finalize 调用一次）。
    - 同时报告 `bad_rate_train/eval`（prevalence，KS 跨期不可比风险提示）。
    """
    report = compute_metrics(model, train_df, eval_df, feature_cols, y_col=y_col)
    report.eval_set = eval_name
    report.bad_rate_train = float((train_df[y_col] == 1).mean())
    report.bad_rate_val = float((eval_df[y_col] == 1).mean())
    if eval_name == "val":
        report.ks_val = report.ks_oot
        report.auc_val = report.auc_oot
        report.psi_val = report.psi_oot
        report.sample_sizes = dict(report.sample_sizes)
        report.sample_sizes["val"] = len(eval_df)
    else:
        report.ks_test = report.ks_oot
        report.auc_test = report.auc_oot
        report.psi_test = report.psi_oot
        report.bad_rate_test = report.bad_rate_val
        report.sample_sizes = dict(report.sample_sizes)
        report.sample_sizes["test"] = len(eval_df)
    return report


class ModelEvalAgent(Specialist):
    """确定性执行（FR-5）。context 需含 model / train_df / oot_df / feature_cols。"""

    def execute(self, context: dict) -> Outcome:
        model = context.get("model")
        train_df = context["train_df"]
        oot_df = context["oot_df"]
        feature_cols = context.get("feature_cols", []) or []

        report = compute_metrics(model, train_df, oot_df, feature_cols)
        context["report"] = report
        context["psi_features"] = report.psi_features
        context["iv_features"] = report.iv_features

        detail = (f"ModelEval: KS_train={report.ks_train:.3f}, KS_oot={report.ks_oot:.3f}, "
                  f"PSI={report.psi_oot:.3f}, Gap={report.gap:.3f}, AUC_oot={report.auc_oot:.3f}.")
        return Outcome(
            updated_metrics={
                "ks_train": report.ks_train, "ks_oot": report.ks_oot,
                "psi_oot": report.psi_oot, "gap": report.gap, "auc_oot": report.auc_oot,
            },
            diagnostic_flags={"evaluated": True},
            detail=detail,
        )