"""v8 类型与序列化兼容（TRD_v8 §12.3 #1-3）。"""
import json

from src.acrm.types import (AgentType, TrajectoryResult, Recipe, CreditEntry,
                            MetricReport, ReweightSpec, CalibrationSpec,
                            recipe_to_dict, recipe_from_dict,
                            credit_entry_to_dict, credit_entry_from_dict,
                            metric_report_from_dict, state_from_dict)


def test_enum_aliases_coexist():
    # canonical + 旧成员共存；旧字符串仍可解析（旧轨迹可读）
    assert AgentType("FeatureSelect") is AgentType.FEATURE_SELECT
    assert AgentType("Adapt") is AgentType.ADAPT
    assert AgentType("DataSelect") is AgentType.DATA_SELECT
    assert AgentType("FeatureFilter") is AgentType.FEATURE_FILTER
    assert AgentType("ModelEval") is AgentType.MODEL_EVAL
    assert AgentType("Explanation") is AgentType.EXPLANATION
    assert TrajectoryResult.PATIENCE_STOPPED.value == "PATIENCE_STOPPED"


def test_recipe_credit_roundtrip():
    r = Recipe(recipe_id="r3", round=3,
               cohort_spec={"obs_window": 90},
               reweight=ReweightSpec(method="time_decay", half_life_days=180, clip=10.0),
               feature_cols=["f1", "f2"], strategy="base",
               calibration=CalibrationSpec(method="prior", target_prevalence=0.2),
               prefilter={"enabled": True})
    r2 = recipe_from_dict(json.loads(json.dumps(recipe_to_dict(r))))
    assert r2.recipe_id == "r3" and r2.reweight.method == "time_decay"
    assert r2.feature_cols == ["f1", "f2"] and r2.calibration.target_prevalence == 0.2

    e = CreditEntry(round=3, action="Adapt", mode="reweight", params={"method": "time_decay"},
                    ks_val_before=0.30, ks_val_after=0.34, delta_ks_val=0.04,
                    accepted=True, model_used="fake", eval_set="val")
    e2 = credit_entry_from_dict(json.loads(json.dumps(credit_entry_to_dict(e))))
    assert e2.accepted and e2.delta_ks_val == 0.04 and e2.eval_set == "val"


def test_legacy_json_compat():
    # 旧 MetricReport / State JSON：缺新字段 → None/默认，不炸
    old_report = {"ks_train": 0.5, "ks_oot": 0.3, "psi_oot": 0.05, "gap": 0.2,
                  "auc_oot": 0.7, "sample_sizes": {"good": 1, "bad": 1}}
    r = metric_report_from_dict(old_report)
    assert r.ks_val is None and r.ks_test is None and r.ks_test_calibrated is None
    assert r.ks_oot == 0.3
    s = state_from_dict({"ks_train": 0.5, "ks_oot": 0.3})
    assert s.ks_val is None and s.rollback_count == 0 and s.accepted is None
    # 非法输入回默认对象
    assert recipe_from_dict(None).strategy == "base"
    assert credit_entry_from_dict("x").action == ""
