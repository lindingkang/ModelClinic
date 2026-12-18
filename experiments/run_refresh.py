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
    return p.parse_args()


def main():
    args = parse_args()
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
    print(f"结果: {summary['result']}（轮数={summary['rounds']}）")
    ks_tr = summary["ks_train"]
    ks_ot = summary["ks_oot"]
    psi = summary["psi_oot"]
    gap = summary["gap"]
    if ks_ot is not None:
        print(f"最终指标: KS_train={ks_tr:.3f}, KS_oot={ks_ot:.3f}, "
              f"PSI={psi:.3f}, Gap={gap:.3f}")
        print(f"触发点（事件口径）: KS_base={event.get('ks_base')}, "
              f"KS_trigger={event.get('ks_trigger')}；Δ={event.get('delta'):+.3f}")
        # HR-8：Rperf = KSfinal − KStrigger（OOT，基准=事件/生产触发时 OOT KS）。
        base_ks = float(event.get("ks_trigger", 0.0) or 0.0)
        target_ks = float(event.get("target_ks") or event.get("ks_base") or 0.0)
        print(f"KS 恢复(Rperf，相对事件 KStrigger={base_ks:.4f}): {ks_ot - base_ks:+.3f}")
        print(f"场景目标 KS={target_ks:.4f} → target_met={ks_ot >= target_ks}；"
              f"结果={summary['result']}")
    else:
        print("未能训练出模型（未发生 TrainStrategist 动作）。")
    print(f"日志: {settings.LOGS_DIR / event['event_id']}")
    return summary


if __name__ == "__main__":
    main()