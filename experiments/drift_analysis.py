"""漂移分析 + 刷新事件固化（ADR-1，FR-20，TRD §6(1)）。

扫描候选 (train, oot) 时间窗 → 基线 LightGBM（无 agent、原始 catalog 特征）训练 + OOT 打分
→ 输出各窗 KS 衰减表 `docs/03_漂移分析.md`（含分年违约率）→ 按 ADR-1 选 Δ≥0.03 的切分
（不足则选漂移最显著时窗）作为事件集，写入 `docs/events.json` 并打印供复制。

纯 CPU 轻量：默认对建模数据做分层子集、限制树数；结果用于事件选择，非完整精度。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from config import settings
from src.acrm.data import loader, feature_engineering, drift

# 候选 (train, oot) 时间窗。OOT 避免 2017 之后的未出清样本（ADR-2 已 DROP Current，
# 掉尾年份坏样本偏少，不适合做 OOT）。
CANDIDATE_WINDOWS = [
    (("2008-06-01", "2009-12-31"), ("2010-01-01", "2011-12-31")),
    (("2010-01-01", "2011-12-31"), ("2012-01-01", "2013-12-31")),
    (("2012-01-01", "2013-12-31"), ("2014-01-01", "2015-12-31")),
    (("2014-01-01", "2015-12-31"), ("2016-01-01", "2017-06-30")),
    (("2008-06-01", "2010-12-31"), ("2011-01-01", "2013-12-31")),
    (("2013-01-01", "2014-12-31"), ("2015-01-01", "2016-12-31")),
]

SCENARIO_LABEL = {
    "structural": "structural",
    "behavioral": "behavioral",
    "mild_stable": "mild_stable",
}


def parse_args():
    p = argparse.ArgumentParser(description="ADR-1 漂移分析与事件固化")
    p.add_argument("--subset", type=int, default=150000, help="建模分层子集规模")
    p.add_argument("--n-est", type=int, default=300, help="基线 LightGBM 树数")
    p.add_argument("--delta", type=float, default=settings.KS_DECAY_DELTA)
    p.add_argument("--data", type=str, default=None, help="原始 gz 路径")
    return p.parse_args()


def _stratified_sample(df, n, seed=42):
    if len(df) <= n:
        return df.reset_index(drop=True)
    good = df[df["y"] == 0]
    bad = df[df["y"] == 1]
    rate = float((df["y"] == 1).mean())
    ng = min(int(round(n * (1 - rate))), len(good))
    nb = min(n - ng, len(bad))
    ng = n - nb
    g = good.sample(n=ng, random_state=seed) if ng < len(good) else good
    b = bad.sample(n=nb, random_state=seed) if nb < len(bad) else bad
    return pd.concat([g, b]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main():
    args = parse_args()
    docs_dir = settings.PROJECT_ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)

    print("[1/3] 加载数据并落子集（缓存 + 内存分层采样）…")
    full = loader.get_modeling_frame()
    frame = _stratified_sample(full, args.subset) if len(full) > args.subset else full
    del full

    print("[2/3] 特征扩张 Phase 0 …")
    catalog, feature_cols = feature_engineering.build_catalog(frame)

    annual = drift.annual_default_rate(frame).round(4)

    print("[3/3] 扫描候选时间窗（基线 LightGBM）…")
    rows = []
    for (tr_win, oot_win) in CANDIDATE_WINDOWS:
        tr, oot = drift.split_train_oot(catalog, tr_win[0], tr_win[1], oot_win[0], oot_win[1])
        if len(tr) < 500 or len(oot) < 300 or (tr["y"] == 1).sum() < 50 or (oot["y"] == 1).sum() < 30:
            print(f"  跳过 {tr_win} -> {oot_win}（样本不足）: "
                  f"train={len(tr)}, oot={len(oot)}, bad_tr={(tr['y']==1).sum()}, bad_oot={(oot['y']==1).sum()}")
            continue
        res = drift.train_baseline_and_score(
            tr, oot, feature_cols, valid_frac=0.2, n_estimators=args.n_est)
        typ = drift.label_drift_type(res["delta"])
        rows.append({
            "train": f"{tr_win[0][:7]}~{tr_win[1][:7]}",
            "oot": f"{oot_win[0][:7]}~{oot_win[1][:7]}",
            "n_train": res["n_train"], "n_oot": res["n_oot"],
            "ks_train": round(res["ks_train"], 4),
            "ks_oot": round(res["ks_oot"], 4),
            "delta": round(res["delta"], 4),
            "psi_oot": round(res["psi_oot"], 4),
            "gap": round(res["gap"], 4),
            "type": typ,
            "windows": [list(tr_win), list(oot_win)],
            "ks_base": round(res["ks_train"], 4),
            "ks_trigger": round(res["ks_oot"], 4),
            "psi_trigger": round(res["psi_oot"], 4),
        })
        print(f"  {tr_win[0][:7]}~{tr_win[1][:7]} -> {oot_win[0][:7]}~{oot_win[1][:7]}: "
              f"KS_train={res['ks_train']:.3f}, KS_oot={res['ks_oot']:.3f}, "
              f"Δ={res['delta']:+.3f}, PSI={res['psi_oot']:.3f} [{typ}]")

    if not rows:
        raise SystemExit("未得到任何有效切分结果，请检查数据窗口与样本量。")

    # ADR-1 事件选择
    rows_sorted = sorted(rows, key=lambda r: -r["delta"])
    hit = [r for r in rows_sorted if r["delta"] >= args.delta]
    selected = hit[:3] if hit else rows_sorted[:3]

    events = []
    for i, r in enumerate(selected):
        typ = r["type"]
        events.append({
            "event_id": f"{typ}_{i}",
            "scenario_type": typ,
            "train_start": r["windows"][0][0], "train_end": r["windows"][0][1],
            "oot_start": r["windows"][1][0], "oot_end": r["windows"][1][1],
            "date": r["windows"][1][0],
            "ks_base": r["ks_base"], "ks_trigger": r["ks_trigger"],
            "delta": r["delta"], "psi_trigger": r["psi_trigger"],
        })

    # 写出 md 报告
    _write_markdown(docs_dir / "03_漂移分析.md", rows, annual, args.delta, selected, hit)
    (docs_dir / "events.json").write_text(
        json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n===== 事件选择结论 =====")
    print(f"候选窗 {len(rows)} 个；Δ≥{args.delta} 的事件 {len(hit)} 个；最终选定 {len(selected)} 个场景：")
    for e in events:
        print(f"  - {e['event_id']}: [{e['scenario_type']}] {e['train_start']}~{e['train_end']}"
              f" -> {e['oot_start']}~{e['oot_end']}  Δ={e['delta']:+.3f}")

    print("\n已固化到 docs/events.json。若需写回 settings.DRIFT_EVENTS，可复制以下内容：")
    print("DRIFT_EVENTS = " + json.dumps(events, ensure_ascii=False, indent=2))

    return events


def _write_markdown(path, rows, annual, delta, selected, hit):
    lines = [
        "# 03 · 漂移分析报告（ADR-1）",
        "",
        f"触发阈值 δ={delta}（KS 相对训练基线衰减）。候选时间窗 {len(rows)} 个；"
        f"Δ≥{delta} 的事件 {len(hit)} 个；最终选定 {len(selected)} 个场景。",
        "",
        "## 分年违约率（坏=1 占比，分母为出清样本）",
        "",
        "| 年份 | 违约率 |",
        "|---|---|",
    ]
    for y, r in annual.items():
        lines.append(f"| {y} | {r:.4f} |")

    lines += ["", "## 各候选时窗 KS 衰减表", ""]
    lines.append("| train | oot | n_train | n_oot | KS_train | KS_oot | Δ | PSI_oot | Gap | 场景 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(
            f"| {r['train']} | {r['oot']} | {r['n_train']} | {r['n_oot']} | "
            f"{r['ks_train']:.4f} | {r['ks_oot']:.4f} | {r['delta']:+.4f} | "
            f"{r['psi_oot']:.4f} | {r['gap']:.4f} | {r['type']} |")

    lines += ["", "## 选定事件集", ""]
    for e in selected:
        lines.append(f"- `{e['train']} -> {e['oot']}`（Δ={e['delta']:+.4f}，{e['type']}）")
    lines += ["", "> 事件切分与触发阈值解耦（ADR-1）：δ=0.03 恒作为『是否需要刷新』判据，"
              "事件构造在 Δ≥0.03 不足时取漂移最显著时窗。"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()