"""消融报告（对齐论文 Table 3 字段，FR-23）。

输出每档 {Rounds, KS, PSI, Gap} + 相对 HPO-Only 锚点的 {∆KS, ∆PSI, ∆Gap}；
显式标注 Alignment = no-DPO surrogate（ADR-5）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings

DEFAULT_KEYS = ["hpo_only", "reweight_only", "calibrate_only",
                "rules_only", "rules_retrieval", "full"]


def _delta(val, anchor, psign=+1):
    if val is None or anchor is None:
        return None
    return psign * (val - anchor)


def render(rows) -> str:
    """rows: list[dict]，每项含 name/rounds/ks_oot/psi_oot/gap（可缺省）。"""
    by_name = {r["name"]: r for r in rows}
    anchor = by_name.get("hpo_only")

    def g(row, key):
        return row.get(key)

    lines = [
        "# 消融报告（对齐论文 Table 3）",
        "",
        "> Alignment Stream 显式标注为 **no-DPO surrogate**（ADR-5），本复现未宣称复现 DPO 对齐。",
        "> v9：`reweight_only`/`calibrate_only` 为确定性静态基线档，选择只看 validation；"
        "单调校准不改变排序 → 其 KS_val 与未校准相同属预期，价值体现在校准后概率质量；"
        "KS_test 为选优完成后的一次性评估，不参与选择。KS 对坏账率（prevalence）敏感，跨期不可直接比较。",
        "",
        "| 配置 | Rounds | KS | KS_val | KS_test | KS_test_cal | PSI | Gap | ∆KS | ∆PSI | ∆Gap |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    order = [k for k in DEFAULT_KEYS if k in by_name]
    for name in order:
        r = by_name[name]
        ks = r.get("ks_oot")
        ks_val = r.get("ks_val")
        ks_test = r.get("ks_test")
        ks_test_cal = r.get("ks_test_calibrated")
        psi = r.get("psi_oot")
        gap = r.get("gap")
        rounds = r.get("rounds")
        dks = _delta(ks, g(anchor, "ks_oot")) if anchor else None
        dpsi = _delta(psi, g(anchor, "psi_oot")) if anchor else None
        dgap = _delta(gap, g(anchor, "gap")) if anchor else None

        ks_s = "—" if ks is None else f"{ks:.3f}"
        ks_val_s = "—" if ks_val is None else f"{ks_val:.3f}"
        psi_s = "—" if psi is None else f"{psi:.3f}"
        gap_s = "—" if gap is None else f"{gap:.3f}"
        rounds_s = "—" if rounds is None else str(rounds)
        dks_s = "—" if dks is None else f"{dks:+.3f}"
        dpsi_s = "—" if dpsi is None else f"{dpsi:+.3f}"
        dgap_s = "—" if dgap is None else f"{dgap:+.3f}"
        ks_test_s = "—" if ks_test is None else f"{ks_test:.3f}"
        ks_cal_s = "—" if ks_test_cal is None else f"{ks_test_cal:.3f}"
        lines.append(f"| {name} | {rounds_s} | {ks_s} | {ks_val_s} | {ks_test_s} | "
                     f"{ks_cal_s} | {psi_s} | {gap_s} | {dks_s} | {dpsi_s} | {dgap_s} |")

    if any(r.get("actions") for r in rows):
        lines += [
            "",
            "## 轨迹差异（检索 / 对齐对决策路径的影响）",
            "",
            "> 最终 `best_report` 可能恰好收敛到同一模型，此时看**路径**与**首个达标轮**才能体现差异。",
            "",
            "| 配置 | 首个达标轮 | 最佳轮 | 动作序列 |",
            "|---|---|---|---|",
        ]
        for name in order:
            r = by_name[name]
            acts = r.get("actions") or []
            ft = r.get("first_target_round")
            br = r.get("best_round")
            lines.append(
                f"| {name} | {'—' if ft is None else ft} | {'—' if br is None else br} | "
                f"{' → '.join(acts) if acts else '—'} |")

    lines += [
        "",
        "说明：",
        "- `KS/PSI/Gap` 为 OOT 口径（KS=KS_oot，PSI=PSI_oot，Gap=|KS_train-KS_oot|）。",
        "- 相对锚点 = HPO-Only（ADR-3）；四档统一固定时序切分与子集（ADR-4）。",
        "- 方向性判定（AC-2）：HPO-Only 稳性最差；Rules 恢复合规但更慢；+Retrieval 提速；"
        "Full 稳定且不失 KS。若未达论文幅度，如实记录差异与原因。",
        "- 若目标沿用 HR-8 默认（事件 ks_base），LC 上不可达 → 各档均 TMAX；"
        "可用 `--target-ks` 指定数据可达目标复跑以观察收敛速度差异。",
        "- 本数据集上三档终值可能相同：说明检索/对齐改变了**决策路径**（见上表）"
        "但最终收敛到同一最优模型；属数据/模型容量限制，非消融失效。",
    ]
    return "\n".join(lines) + "\n"


def main():
    p = settings.PROJECT_ROOT / "docs" / "ablation_results.json"
    if not p.exists():
        print("未找到 docs/ablation_results.json，请先运行 python -m experiments.run_ablation")
        return
    rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
    print(render(rows))


if __name__ == "__main__":
    main()