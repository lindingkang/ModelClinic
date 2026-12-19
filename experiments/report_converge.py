"""v9 收敛实验汇总工具（纯只读）：哨兵 + trajectory + final_test_eval + credit.jsonl
→ docs/收敛实验报告.md。

- 直接读原始 JSON（不依赖 load_trajectory——其 _from_dict 不解析 v8 新字段）。
- 任何文件缺失/损坏 → 对应字段 None（渲染 "—"），不抛；单事件异常跳过并列 warning。

用法：
    python3 -m experiments.report_converge --stdout
    python3 -m experiments.report_converge            # 写 docs/收敛实验报告.md
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_EVENTS = "structural_0,behavioral_0,mild_stable_0"
DASH = "—"


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _latest_trajectory(logs_dir: Path, event_id: str) -> Path | None:
    files = sorted(glob.glob(str(logs_dir / f"converge_{event_id}" / "trajectory_*.json")))
    return Path(files[-1]) if files else None


def collect_event(event_id: str, state_dir: Path, logs_dir: Path) -> dict:
    """聚合单事件的全部可得指标；缺文件 → None。"""
    row: dict = {"event": event_id}
    sent = _read_json(state_dir / f"converge_{event_id}.json")
    s = (sent or {}).get("summary") or {}
    row["result"] = s.get("result")
    row["rounds"] = s.get("rounds")
    row["elapsed_s"] = s.get("elapsed_s")
    row["target_ks"] = s.get("target_ks")
    row["trigger_ks"] = s.get("ks_trigger")
    row["actions"] = s.get("actions") or []

    traj = _latest_trajectory(logs_dir, event_id)
    row["traj_file"] = traj.name if traj else None
    best_val = final_val = rb = rsb = acc_rounds = None
    vals: list = []
    if traj is not None:
        d = _read_json(traj)
        if isinstance(d, dict) and isinstance(d.get("steps"), list):
            vals = []
            for st in d["steps"]:
                sv = st.get("state", {}).get("ks_val")
                if sv is None:
                    # 旧轨迹兼容：steps 只含 pre-finalize 状态，其 ks_oot 恒为 val 别名
                    sv = st.get("state", {}).get("ks_oot")
                if sv is not None:
                    vals.append(float(sv))
            if vals:
                best_val, final_val = max(vals), vals[-1]
            last = d["steps"][-1].get("state", {}) if d["steps"] else {}
            rb = last.get("rollback_count")
            rsb = last.get("rounds_since_best")
            acc_rounds = sum(1 for st in d["steps"]
                             if st.get("state", {}).get("accepted") is True)
    fin = (_read_json(logs_dir / f"converge_{event_id}" / "final_test_eval.json") or {})
    te = fin.get("test_eval") or {}
    row["test_available"] = te.get("available")
    row["ks_test"] = te.get("ks_test")
    row["auc_test"] = te.get("auc_test")
    row["ks_test_calibrated"] = te.get("ks_test_calibrated")
    row["bad_rate_test"] = te.get("bad_rate_test")
    row["test_size"] = te.get("test_size")

    n_credit = n_acc = 0
    delta_sum = 0.0
    credit_after_vals: list = []
    try:
        cp = logs_dir / f"converge_{event_id}" / "credit.jsonl"
        if cp.exists():
            for line in cp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                n_credit += 1
                n_acc += int(bool(e.get("accepted")))
                delta_sum += float(e.get("delta_ks_val") or 0.0)
                if e.get("ks_val_after") is not None:
                    credit_after_vals.append(float(e["ks_val_after"]))
    except Exception:
        pass

    # best/final 以 credit 的执行后口径优先（steps 存轮前状态，1 轮场景会漏掉提升）
    all_vals = vals + credit_after_vals
    if all_vals:
        best_val = max(all_vals)
        final_val = (credit_after_vals[-1] if credit_after_vals
                     else (vals[-1] if vals else None))
    row["best_ks_val"] = best_val
    row["final_ks_val"] = final_val
    row["rollback_count"] = rb
    row["rounds_since_best"] = rsb
    row["accepted_rounds"] = acc_rounds
    row["n_credit"] = n_credit or None
    row["n_accepted"] = n_acc if n_credit else None
    row["accept_rate"] = (n_acc / n_credit) if n_credit else None
    row["mean_delta"] = (delta_sum / n_credit) if n_credit else None
    return row


def _fmt(v, pct=False, sign=False) -> str:
    if v is None:
        return DASH
    try:
        if pct:
            return f"{float(v):.0%}"
        return f"{float(v):+.4f}" if sign else f"{float(v):.4f}"
    except (TypeError, ValueError):
        return DASH


def render_md(rows: list) -> str:
    rows = [r for r in rows if r]
    if not rows:
        return ("# 收敛实验报告\n\n（无可用 converge 哨兵——收敛实验未完成或未运行。）\n")
    lines = [
        "# 收敛实验报告（v8 闭环，可达目标 ks_trigger）",
        "",
        "> 口径：`KS_val` 为 OOT 前段 validation（全部决策口径）；`KS_test` 为 finalize 一次性评估"
        "（不参与选择）；`best_KS_val` 取轨迹各步 `state.ks_val` 的最大值。"
        "`PATIENCE_STOPPED` = 连续 K 轮无新 best 早停；`CONVERGED` = validation 上护栏+目标双达标。"
        "KS 对坏账率（prevalence）敏感，跨期不可直接比较。",
        "",
        "| 事件 | 结果 | 轮数 | best_KS_val | final_KS_val | 目标 ks_trigger | KS_test | "
        "KS_test_cal | bad_rate_test | 回滚 | 末轮rsb | 达标轮 | 耗时s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['event']} | {r.get('result') or DASH} | {r.get('rounds') if r.get('rounds') is not None else DASH} "
            f"| {_fmt(r.get('best_ks_val'))} | {_fmt(r.get('final_ks_val'))} "
            f"| {_fmt(r.get('target_ks'))} | {_fmt(r.get('ks_test'))} "
            f"| {_fmt(r.get('ks_test_calibrated'))} | {_fmt(r.get('bad_rate_test'))} "
            f"| {r.get('rollback_count') if r.get('rollback_count') is not None else DASH} "
            f"| {r.get('rounds_since_best') if r.get('rounds_since_best') is not None else DASH} "
            f"| {r.get('accepted_rounds') if r.get('accepted_rounds') is not None else DASH} "
            f"| {r.get('elapsed_s') if r.get('elapsed_s') is not None else DASH} |")
    lines += ["", "## 信用摘要", "",
              "| 事件 | credit 条数 | accepted | accept_rate | meanΔ | 动作序列 |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        actions = r.get("actions") or []
        act_s = " → ".join(actions) if actions else DASH
        lines.append(
            f"| {r['event']} | {r.get('n_credit') if r.get('n_credit') is not None else DASH} "
            f"| {r.get('n_accepted') if r.get('n_accepted') is not None else DASH} "
            f"| {_fmt(r.get('accept_rate'), pct=True)} "
            f"| {_fmt(r.get('mean_delta'), sign=True)} | {act_s} |")
    lines += ["", "## 脚注", "",
              "- `meanΔ` 为该事件全部 credit 的 Δks_val 均值（validation 口径）。",
              "- `末轮rsb` = rounds_since_best 的最后值（patience 判据）。",
              "- 轨迹文件与明细：`logs/converge_<event>/`（trajectory_*.json / credit.jsonl / "
              "final_test_eval.json / round_<t>.json）。",
              ]
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description="v9 收敛实验汇总工具（纯只读）")
    p.add_argument("--state-dir", type=Path, default=Path("logs/.suite"))
    p.add_argument("--logs-dir", type=Path, default=Path("logs"))
    p.add_argument("--events", type=str, default=DEFAULT_EVENTS)
    p.add_argument("--out", type=Path, default=Path("docs/收敛实验报告.md"))
    p.add_argument("--stdout", action="store_true")
    args = p.parse_args()

    events = [e.strip() for e in args.events.split(",") if e.strip()]
    rows, warnings = [], []
    for ev in events:
        if not (args.state_dir / f"converge_{ev}.json").exists():
            warnings.append(f"{ev}: 无 converge 哨兵（未运行或未完成），跳过")
            continue
        try:
            rows.append(collect_event(ev, args.state_dir, args.logs_dir))
        except Exception as e:  # noqa: BLE001
            warnings.append(f"{ev}: 汇总失败 {e}")
    md = render_md(rows)
    if args.stdout:
        print(md)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        print(f"报告已写入 {args.out}")
    for w in warnings:
        print(f"[warn] {w}", file=sys.stderr)
    if not rows and not warnings:
        print("收敛实验未完成/无哨兵。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
