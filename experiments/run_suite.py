"""可断点续跑 + 自动重试的实验套件（防终端中断 / 崩溃）。

设计要点：
- **断点**：每个 step 成功后写 `logs/.suite/<step>.json` 哨兵；重跑时自动跳过（--force 可强制）。
- **重试**：每个 step 内建指数退避重试（--retries，默认 3）。
- **互斥**：`logs/.suite/lock` 文件锁，避免重复启动。
- **原子写**：哨兵/摘要先写临时文件再 rename。
- 配合 `experiments/supervise.sh` 使用：进程级硬崩溃时由 supervisor 从断点重启。

用法：
    python3 -m experiments.run_suite --steps ablation,refresh --target-ks 0.31
    python3 -m experiments.run_suite --steps ablation --force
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


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sentinel(state_dir: Path, step: str) -> Path:
    return state_dir / f"{step}.json"


def _load_done(state_dir: Path, step: str) -> dict | None:
    p = _sentinel(state_dir, step)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _mark_done(state_dir: Path, step: str, summary: dict) -> None:
    payload = {"step": step, "finished_at": _now(), "summary": summary}
    _atomic_write(_sentinel(state_dir, step),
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


def step_ablation(args) -> dict:
    cmd = [sys.executable, "-m", "experiments.run_ablation",
           "--scenario", args.scenario, "--subset", str(args.subset),
           "--tmax", str(args.tmax), "--best-of-n", str(args.best_of_n)]
    if args.target_ks is not None:
        cmd += ["--target-ks", str(args.target_ks)]
    if args.continue_on_unmet:
        cmd.append("--continue-on-unmet")
    print(f"[{_now()}] run: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    p = ROOT / "docs" / "ablation_results.json"
    out = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return {"target_ks": args.target_ks, "rows": [
        {k: r.get(k) for k in ("name", "rounds", "result", "ks_oot", "psi_oot",
                               "gap", "first_target_round", "best_round", "actions")}
        for r in out.get("rows", [])]}


def step_refresh(args) -> dict:
    from experiments import _common
    from src.acrm.orchestrator import Orchestrator

    events = _common.load_events()
    event = _common.find_event(events, args.scenario)
    print(f"[{_now()}] prepare_data subset={args.subset}", flush=True)
    frame, fcols, tw, ow = _common.prepare_data(
        event, train_subset=args.subset, oot_subset=max(args.subset // 2, 400))
    sc = _common.build_scenario(event, tmax=args.refresh_tmax,
                                best_of_n=args.best_of_n)
    sc.scenario_id = f"suite_{args.scenario}"
    sc.continue_on_unmet_terminate = True
    if args.target_ks is not None:
        sc.target_ks = float(args.target_ks)
    orch = Orchestrator(scenario=sc, trigger=_common.build_trigger(event),
                        frame=frame, catalog_features=fcols,
                        train_window=tw, oot_window=ow)
    t0 = time.time()
    traj = orch.run()
    r = orch.best_report
    out = {
        "result": traj.result.value,
        "rounds": len(traj.steps),
        "elapsed_s": round(time.time() - t0, 1),
        "target_ks": sc.target_ks,
        "ks_oot": None if r is None else r.ks_oot,
        "ks_train": None if r is None else r.ks_train,
        "psi_oot": None if r is None else r.psi_oot,
        "gap": None if r is None else r.gap,
    }
    _atomic_write(ROOT / "logs" / ".suite" / "refresh_summary.json",
                  json.dumps(out, ensure_ascii=False, indent=2))
    print(f"[{_now()}] SUMMARY " + json.dumps(out, ensure_ascii=False), flush=True)
    return out


STEPS = {"ablation": step_ablation, "refresh": step_refresh}


def parse_args():
    p = argparse.ArgumentParser(description="可断点续跑的实验套件")
    p.add_argument("--steps", default="ablation",
                   help="逗号分隔：ablation,refresh")
    p.add_argument("--scenario", default="mild_stable_0")
    p.add_argument("--subset", type=int, default=50000)
    p.add_argument("--tmax", type=int, default=8)
    p.add_argument("--refresh-tmax", type=int, default=25)
    p.add_argument("--best-of-n", type=int, default=1)
    p.add_argument("--target-ks", type=str, default="none",
                   help="覆盖目标 OOT KS；none=沿用 HR-8 默认（事件 ks_base）")
    p.add_argument("--continue-on-unmet", action="store_true")
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--backoff", type=float, default=15.0)
    p.add_argument("--state-dir", type=Path, default=ROOT / "logs" / ".suite")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    raw = str(args.target_ks).strip().lower()
    args.target_ks = None if raw in ("", "none", "null") else float(raw)
    lock = _acquire_lock(args.state_dir)
    if lock is None:
        return 0

    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    for step in steps:
        if step not in STEPS:
            print(f"[{_now()}] 未知 step: {step}", flush=True)
            return 2
        done = _load_done(args.state_dir, step)
        if done and not args.force:
            print(f"[{_now()}] 跳过已完成 step={step}（{done.get('finished_at')}）",
                  flush=True)
            continue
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
