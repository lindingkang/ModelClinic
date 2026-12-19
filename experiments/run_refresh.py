"""单次端到端刷新（AC-1，FR-13/14）。

预置一个 DRIFT_EVENTS 事件 + ScenarioConfig -> 全流程主循环 -> 落盘轨迹/审计
-> 打印最终 KS/PSI/Gap 或失败原因。

默认冒烟：分层子集 + tmax=3 + best_of_n=1（真实调用 LLM，个位数调用）。
`--full` 切完整精度（不分子集）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from experiments import _common


def parse_args():
    p = argparse.ArgumentParser(description="AC-1 单次端到端刷新")
    p.add_argument("--scenario", type=str, default=None, help="事件 id")
    p.add_argument("--subset", type=int, default=settings.EVAL_SUBSET_SIZE, help="训练子集规模（0=不采样）")
    p.add_argument("--tmax", type=int, default=8)   # HR-7：≥6，留重复步余量
    p.add_argument("--best-of-n", type=int, default=None,
                   help="候选数；默认取 settings.BEST_OF_N（alignment 开启时>1 才生效，HR-5）")
    p.add_argument("--full", action="store_true", help="完整精度（不分子集）")
    p.add_argument("--legacy-actions", action="store_true",
                   help="v8 回退：prompt/执行保留旧六专家语义（TRD_v8 §14）")
    p.add_argument("--compat-v7", action="store_true",
                   help="v8 总开关关闭：不切 test、不 accept/rollback/patience")
    return p.parse_args()


def main():
    args = parse_args()
    if args.legacy_actions:
        settings.LEGACY_ACTIONS = True
    if args.compat_v7:
        settings.V8_ENABLED = False
    events = _common.load_events()
    event = _common.find_event(events, args.scenario)

    train_subset = None if args.full else (args.subset or None)
    oot_subset = None if args.full else max((train_subset or 0) // 2, 400)

    print(f"事件: {event['event_id']}  {event['train_start']}~{event['train_end']}"
          f" -> {event['oot_start']}~{event['oot_end']}  Δ={event.get('delta')}")
    print("[1/2] 数据准备 + 特征扩张 Phase 0 …")
    frame, feature_cols, train_window, oot_window = _common.prepare_data(
        event, train_subset=train_subset, oot_subset=oot_subset)
    print(f"     catalog 特征数={len(feature_cols)}，样本数={len(frame)}")

    scenario = _common.build_scenario(event, tmax=args.tmax, best_of_n=args.best_of_n)
    trigger = _common.build_trigger(event)

    print("[2/2] 运行 ACRM 主循环（真实 LLM 决策）…")
    summary = _common.run_orchestrator(event, scenario, trigger, frame, feature_cols,
                                       train_window, oot_window)

    print("\n===== 端到端刷新结果 =====")
    print(f"结果: {summary['result']}（轮数={summary['rounds']}，"
          f"回滚={summary.get('rollback_count', 0)}）")
    ks_tr = summary["ks_train"]
    ks_val = summary.get("ks_val")
    ks_test = summary.get("ks_test")
    ks_ot = summary["ks_oot"]
    psi = summary["psi_oot"]
    gap = summary["gap"]
    if ks_val is not None:
        # v8：KS_val/KS_test 双口径 + prevalence 风险提示（TRD_v8 §8.3）
        auc_val, auc_test = summary.get("auc_val"), summary.get("auc_test")
        ks_cal = summary.get("ks_test_calibrated")
        br_tr, br_va, br_te = (summary.get("bad_rate_train"), summary.get("bad_rate_val"),
                               summary.get("bad_rate_test"))
        print(f"KS_train={ks_tr:.3f}, KS_val={ks_val:.3f}"
              + (f", KS_test={ks_test:.3f}" if ks_test is not None else "（test 不可用）")
              + (f", KS_test_calibrated={ks_cal:.3f}" if ks_cal is not None else ""))
        print(f"AUC_val={auc_val if auc_val is None else round(auc_val, 4)}, "
              f"AUC_test={auc_test if auc_test is None else round(auc_test, 4)}")
        print(f"bad_rate: train={br_tr}, val={br_va}, test={br_te}"
              "（提示：KS 对坏账率敏感，跨期不可直接比较）")
        print(f"模型级 PSI(val 口径)={psi:.3f}, Gap={gap:.3f}")
    elif ks_ot is not None:
        print(f"最终指标: KS_train={ks_tr:.3f}, KS_oot={ks_ot:.3f}, "
              f"PSI={psi:.3f}, Gap={gap:.3f}")
    if ks_ot is not None or ks_val is not None:
        print(f"触发点（事件口径）: KS_base={event.get('ks_base')}, "
              f"KS_trigger={event.get('ks_trigger')}；Δ={event.get('delta'):+.3f}")
        # HR-8：Rperf = KSfinal − KStrigger（OOT，基准=事件/生产触发时 OOT KS）。
        base_ks = float(event.get("ks_trigger", 0.0) or 0.0)
        target_ks = float(event.get("target_ks") or event.get("ks_base") or 0.0)
        final_ks = ks_val if ks_val is not None else ks_ot
        print(f"KS 恢复(Rperf，相对事件 KStrigger={base_ks:.4f}): {final_ks - base_ks:+.3f}")
        print(f"场景目标 KS={target_ks:.4f} → target_met={final_ks >= target_ks}；"
              f"结果={summary['result']}")
    else:
        print("未能训练出模型（未发生 TrainStrategist 动作）。")
    print(f"日志: {settings.LOGS_DIR / event['event_id']}")
    return summary


if __name__ == "__main__":
    main()