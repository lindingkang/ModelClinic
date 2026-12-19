"""可断点续跑 + 自动重试的实验套件（防终端中断 / 崩溃）。

设计要点：
- **断点**：每个 step / 每个场景成功后写 `logs/.suite/<key>.json` 哨兵；重跑自动跳过（--force）。
- **重试**：每个 step 内建指数退避重试（--retries，默认 3）。
- **互斥**：`logs/.suite/lock` 文件锁，避免重复启动。
- **原子写**：哨兵/摘要先写临时文件再 rename。
- 配合 `experiments/supervise.sh` 使用：进程级硬崩溃时由 supervisor 从断点重启。

steps：
- `scenarios`：三个漂移事件（structural_0 / behavioral_0 / mild_stable_0），
  论文目标（事件 ks_base），高 tmax + 未达标禁止提前终止。
- `converge`：同三事件，目标改为可达的 ks_trigger，验证能否真正收敛。
- `ablation`：四档消融（HPO-Only / Rules / +Retrieval / Full）。

用法：
    python3 -m experiments.run_suite --steps scenarios,converge,ablation
    STEPS=scenarios,converge,ablation setsid bash experiments/supervise.sh >/dev/null 2>&1 &
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402

EVENTS = ["structural_0", "behavioral_0", "mild_stable_0"]


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sentinel(state_dir: Path, key: str) -> Path:
    return state_dir / f"{key}.json"


def _load_done(state_dir: Path, key: str) -> dict | None:
    p = _sentinel(state_dir, key)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _mark_done(state_dir: Path, key: str, summary: dict) -> None:
    payload = {"step": key, "finished_at": _now(), "summary": summary}
    _atomic_write(_sentinel(state_dir, key),
                  json.dumps(payload, ensure_ascii=False, indent=2))


def _acquire_lock(state_dir: Path):
    state_dir.mkdir(parents=True, exist_ok=True)
    fh = open(state_dir / "lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[{_now()}] 已有套件实例在运行（lock 占用），本次退出。", flush=True)
        fh.close()
        return None
    fh.write(f"pid={os.getpid()} start={_now()}\n")
    fh.flush()
    return fh


def _run_scenario(event_id: str, target_ks: float, tmax: int, tag: str,
                  args) -> dict:
    from experiments import _common
    from src.acrm.orchestrator import Orchestrator

    key = f"{tag}_{event_id}"
    done = _load_done(args.state_dir, key)
    if done and not args.force:
        print(f"[{_now()}] 跳过 {key}（{done.get('finished_at')}）", flush=True)
        return done.get("summary", {})

    events = _common.load_events()
    event = _common.find_event(events, event_id)
    print(f"[{_now()}] === {key} target_ks={target_ks} tmax={tmax} ===", flush=True)
    frame, fcols, tw, ow = _common.prepare_data(
        event, train_subset=args.subset, oot_subset=max(args.subset // 2, 400))
    sc = _common.build_scenario(event, tmax=tmax, best_of_n=args.best_of_n)
    sc.scenario_id = key
    sc.continue_on_unmet_terminate = True
    sc.target_ks = float(target_ks)
    orch = Orchestrator(scenario=sc, trigger=_common.build_trigger(event),
                        frame=frame, catalog_features=fcols,
                        train_window=tw, oot_window=ow)
    t0 = time.time()
    traj = orch.run()
    r = orch.best_report
    out = {
        "event": event_id,
        "tag": tag,
        "result": traj.result.value,
        "rounds": len(traj.steps),
        "elapsed_s": round(time.time() - t0, 1),
        "target_ks": sc.target_ks,
        "ks_trigger": event.get("ks_trigger"),
        "ks_base": event.get("ks_base"),
        "ks_oot": None if r is None else r.ks_oot,
        "ks_train": None if r is None else r.ks_train,
        "psi_oot": None if r is None else r.psi_oot,
        "gap": None if r is None else r.gap,
        "actions": [st.action.agent.value for st in traj.steps],
    }
    _mark_done(args.state_dir, key, out)
    print(f"[{_now()}] SUMMARY " + json.dumps(out, ensure_ascii=False), flush=True)
    return out


def step_scenarios(args) -> dict:
    out = {}
    for eid in EVENTS:
        from experiments import _common
        ev = _common.find_event(_common.load_events(), eid)
        out[eid] = _run_scenario(eid, float(ev.get("ks_base")), args.scenario_tmax,
                                  "paper", args)
    return out


def step_converge(args) -> dict:
    out = {}
    for eid in EVENTS:
        from experiments import _common
        ev = _common.find_event(_common.load_events(), eid)
        out[eid] = _run_scenario(eid, float(ev.get("ks_trigger")), args.converge_tmax,
                                  "converge", args)
    return out


def step_ablation(args) -> dict:
    cmd = [sys.executable, "-m", "experiments.run_ablation",
           "--scenario", args.scenario, "--subset", str(args.subset),
           "--tmax", str(args.tmax), "--best-of-n", str(args.best_of_n)]
    if args.continue_on_unmet:
        cmd.append("--continue-on-unmet")
    print(f"[{_now()}] run: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    p = ROOT / "docs" / "ablation_results.json"
    out = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return {"target_ks": None, "rows": [
        {k: r.get(k) for k in ("name", "rounds", "result", "ks_oot", "psi_oot",
                               "gap", "first_target_round", "best_round", "actions")}
        for r in out.get("rows", [])]}


def step_v8_smoke(args) -> dict:
    """v8 冒烟：小 subset + tmax=3 + best-of-n 1，验证 OOT 切分/接受回滚/信用日志链路。"""
    cmd = [sys.executable, "-m", "experiments.run_refresh",
           "--scenario", args.scenario, "--subset", "2000",
           "--tmax", "3", "--best-of-n", "1"]
    print(f"[{_now()}] run: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    return {"scenario": args.scenario, "subset": 2000, "tmax": 3}


def step_converge_report(args) -> dict:
    """v9：converge 哨兵 → docs/收敛实验报告.md（纯只读；失败不影响既有 step）。"""
    from experiments import report_converge
    events = [e.strip() for e in args.events.split(",")] if hasattr(args, "events") else \
        [e.strip() for e in __import__("experiments.report_converge",
                                       fromlist=["DEFAULT_EVENTS"]).DEFAULT_EVENTS.split(",")]
    rows = []
    for ev in events:
        if (args.state_dir / f"converge_{ev}.json").exists():
            rows.append(report_converge.collect_event(ev, args.state_dir, args.logs_dir))
    md = report_converge.render_md(rows)
    out = args.state_dir.parent.parent / "docs" / "收敛实验报告.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    return {"events": [r["event"] for r in rows], "out": str(out)}


STEPS = {"scenarios": step_scenarios, "converge": step_converge,
         "ablation": step_ablation, "v8_smoke": step_v8_smoke,
         "converge_report": step_converge_report}


def parse_args():
    p = argparse.ArgumentParser(description="可断点续跑的实验套件")
    p.add_argument("--steps", default="scenarios,converge,ablation",
                   help="逗号分隔：scenarios,converge,ablation")
    p.add_argument("--scenario", default="mild_stable_0")
    p.add_argument("--subset", type=int, default=50000)
    p.add_argument("--tmax", type=int, default=8)
    p.add_argument("--scenario-tmax", type=int, default=80,
                   help="三场景论文目标的轮次上限（不限轮次≈80）")
    p.add_argument("--converge-tmax", type=int, default=40,
                   help="可达目标收敛测试的轮次上限")
    p.add_argument("--best-of-n", type=int, default=1)
    p.add_argument("--continue-on-unmet", action="store_true")
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--backoff", type=float, default=15.0)
    p.add_argument("--state-dir", type=Path, default=ROOT / "logs" / ".suite")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    lock = _acquire_lock(args.state_dir)
    if lock is None:
        return 0

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    for step in steps:
        if step not in STEPS:
            print(f"[{_now()}] 未知 step: {step}", flush=True)
            return 2
        # 注意：scenarios/converge 内部按场景断点，step 哨兵仅代表全部完成。
        fn = STEPS[step]
        for attempt in range(1, args.retries + 1):
            try:
                print(f"[{_now()}] step={step} 第 {attempt}/{args.retries} 次开始",
                      flush=True)
                summary = fn(args)
                _mark_done(args.state_dir, step, summary)
                print(f"[{_now()}] step={step} 完成", flush=True)
                break
            except Exception as e:
                print(f"[{_now()}] step={step} 第 {attempt} 次失败: {e!r}",
                      flush=True)
                traceback.print_exc()
                if attempt >= args.retries:
                    print(f"[{_now()}] step={step} 重试耗尽，退出（可从断点续跑）",
                          flush=True)
                    return 1
                wait = args.backoff * (2 ** (attempt - 1))
                print(f"[{_now()}] {wait:.0f}s 后重试…", flush=True)
                time.sleep(wait)

    print(f"[{_now()}] ALL STEPS DONE", flush=True)
    lock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
