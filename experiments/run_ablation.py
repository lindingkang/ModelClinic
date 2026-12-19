"""四档渐进消融（FR-22 / FR-23，AC-2，TRD §6(3)）。

同一固定时序切分 + 同一子集（ADR-4）；相对锚点 = HPO-Only（ADR-3）。
- HPO-Only         : 固定 stale cohort + 原始特征，仅确定性网格超参搜索（无 agent）
- Rules Only       : Rule Stream + Orchestrator（无 Retrieval / 无 Alignment）
- Rules+Retrieval  : 再加 Retrieval few-shot
- Full             : 三流齐全（Alignment 为 no-DPO surrogate）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from experiments import _common
from experiments import report as report_mod


def parse_args():
    p = argparse.ArgumentParser(description="AC-2 四档消融")
    p.add_argument("--scenario", type=str, default=None)
    p.add_argument("--subset", type=int, default=settings.EVAL_SUBSET_SIZE)
    p.add_argument("--tmax", type=int, default=8)   # HR-7
    p.add_argument("--best-of-n", type=int, default=None)
    p.add_argument("--target-ks", type=float, default=None,
                   help="覆盖场景目标 OOT KS（默认走 HR-8：事件 ks_base，LC 上不可达）")
    p.add_argument("--continue-on-unmet", action="store_true",
                   help="未达标时禁止 LLM 提前终止（会跑满 tmax）")
    p.add_argument("--full", action="store_true", help="完整精度（不分子集）")
    p.add_argument("--skip-static", action="store_true",
                   help="v9：跳过 reweight_only/calibrate_only 静态基线档")
    return p.parse_args()


def main():
    args = parse_args()
    events = _common.load_events()
    event = _common.find_event(events, args.scenario)

    train_subset = None if args.full else (args.subset or None)
    oot_subset = None if args.full else max((train_subset or 0) // 2, 400)

    print(f"事件: {event['event_id']}（四档统一此切分 + 子集）")
    print("[1/2] 数据准备 + 特征扩张 …")
    frame, feature_cols, train_window, oot_window = _common.prepare_data(
        event, train_subset=train_subset, oot_subset=oot_subset)
    print(f"     catalog 特征数={len(feature_cols)}，样本数={len(frame)}")

    from src.acrm.data.drift import filter_window
    train_df = filter_window(frame, *train_window)
    oot_df = filter_window(frame, *oot_window)

    # v8：HPO 档也以 validation 选策略（test 不参与选择）
    val_df, test_df, _ = _common.split_oot_df(oot_df)

    # ---- HPO-Only（锚点，离线）----
    print("[2/2] HPO-Only（离线网格搜索）…")
    rows = [_common.run_hpo_only(train_df, val_df, feature_cols, val_df=val_df)]

    # ---- v9：静态基线档（确定性，选择只看 validation；--skip-static 复现 v8 行为）----
    if getattr(settings, "V9_ENABLED", True) and not args.skip_static:
        for fn, label in ((_common.run_static_reweight, "reweight_only"),
                          (_common.run_static_calibrate, "calibrate_only")):
            print(f"  运行静态基线 {label} …")
            try:
                rows.append(fn(train_df, val_df, test_df, feature_cols))
            except Exception as e:  # noqa: BLE001 静态档失败不阻断 agent 档
                rows.append({"name": label, "error": str(e)[:200]})

    # ---- 三档 agent 消融（统一开关）----
    switch_sets = [
        ("rules_only", dict(use_retrieval=False, use_alignment=False)),
        ("rules_retrieval", dict(use_retrieval=True, use_alignment=False)),
        ("full", dict(use_retrieval=True, use_alignment=True)),
    ]
    for name, switches in switch_sets:
        print(f"  运行 {name} …")
        overrides = dict(switches)
        if args.target_ks is not None:
            overrides["target_ks"] = float(args.target_ks)
        if args.continue_on_unmet:
            overrides["continue_on_unmet_terminate"] = True
        scenario = _common.build_scenario(
            event, tmax=args.tmax, best_of_n=args.best_of_n,
            scenario_id=name, **overrides)
        trigger = _common.build_trigger(event)
        summary = _common.run_orchestrator(
            event, scenario, trigger, frame, feature_cols, train_window, oot_window)
        summary["name"] = name
        rows.append(summary)

    out = {
        "event": event["event_id"],
        "rows": [_strip(r) for r in rows],
    }
    (settings.PROJECT_ROOT / "docs" / "ablation_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    md = report_mod.render([_strip(r) for r in rows])
    (settings.PROJECT_ROOT / "docs" / "05_消融报告.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return out


def _strip(r):
    return {k: v for k, v in r.items() if k != "report"}


if __name__ == "__main__":
    main()