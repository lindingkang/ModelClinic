"""集中管理全部 prompt 模板（TRD §4.8 / §4.9，HR-2 / HR-3）。

关键职责边界（HR-2）：
- **Orchestrator 只产出「路由动作 + 高层语义意图 + 理由」**，不替专家决定产物
  （不输出特征清单 / cohort DSL / 具体 strategy）。
- 各专家依据**自身 typed input**（HR-3，对齐论文 Table 1 的 Input 列）自行产出产物。

所有模板函数化、可审计：同一输入必然产出同一 prompt，供 `audit` 落盘 `llm_request` 复用。
"""
from __future__ import annotations

from src.acrm.types import State, MetricReport, ScenarioConfig

# 动作枚举（v8 canonical：3 专家 + 终止；旧六专家保留为 LEGACY_ACTION_ENUM）
ACTION_ENUM = ["FeatureSelect", "TrainStrategist", "Adapt", "Terminate"]
LEGACY_ACTION_ENUM = ["DataSelect", "FeatureSelect", "FeatureFilter",
                      "TrainStrategist", "ModelEval", "Explanation", "Terminate"]

ADAPT_MODES = ["cohort", "reweight", "calibrate", "adapt_train"]


def action_enum(legacy: bool = False) -> list:
    """动作枚举（legacy=True 时返回旧六专家语义，供 --legacy-actions 回退）。"""
    return list(LEGACY_ACTION_ENUM) if legacy else list(ACTION_ENUM)

# 训练策略枚举（与 models.solver 支持一致）
STRATEGY_ENUM = ["base", "high_regularization", "generalization", "more_capacity"]


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def _rule_ban_list(cfg: ScenarioConfig) -> str:
    """Rule Stream 四条硬约束的枚举式禁令（对齐论文 E.6 软引导，主形态是代码硬拦截）。"""
    return (
        "硬约束（不可违反，违反将被确定性规则引擎拒绝）：\n"
        f"1. FEATURE_PSI：任何入选特征的 PSI 必须 < {cfg.feature_psi_threshold:.2f}；"
        "不得选择 PSI 超阈的特征。\n"
        f"2. OBS_WINDOW：观察窗口 obs_window 不得超过 {cfg.max_obs_window_days} 天。\n"
        "3. LEAKAGE：任何 cohort 过滤字段、特征提名、训练特征均不得使用泄露列"
        "（还款表现类/事后查询类/困难结算类，如 total_pymnt、last_fico_range_*、"
        "policy_code、recoveries 等）。\n"
        f"4. MIN_SAMPLE：好/坏样本每个分段不得少于 {cfg.min_sample_per_segment}。\n"
    )


def _preference_guide() -> str:
    """偏好引导：稳定性 > 泛化 > 原始性能（no-DPO surrogate，ADR-5）。"""
    return (
        "决策偏好（no-DPO surrogate，确定性复合评分替代）：\n"
        "稳定性 > 泛化 > 原始性能，即优先保证最终 PSI < 阈值，其次压低 Gap"
        "(|训练KS - OOT KS|)，最后才是 OOT KS 的绝对提升。\n"
        "不要为了拉高 KS 而牺牲稳定性（例如剔除波动客群把 KS 抬上去却让 PSI 飙升)。\n"
    )


def _routing_schema(legacy_actions: bool = False) -> str:
    enum = LEGACY_ACTION_ENUM if legacy_actions else ACTION_ENUM
    extra = ""
    if not legacy_actions:
        extra = (
            "\nAdapt 说明：统一「数据/分布适应」专家，mode ∈ {' / ".join(ADAPT_MODES) + "]}；"
            "你只决定 mode 与高层意图，具体参数由专家依据 typed input 决定。\n"
        )
    return (
        "你的输出是**单步路由计划**（不要一次性规划全轨迹），必须输出如下 JSON：\n"
        '{"action": "<enum>", "intent": "一句话高层语义意图", "reasoning": "一句话理由"}\n'
        f"action 取值：{' / '.join(enum)}。\n"
        + extra +
        "意图示例：\"在稳定优先下恢复 validation KS\"、\"缓解 fico/income 类特征的漂移\"、"
        "\"尝试抗过拟合策略压低 Gap\"、\"用时间衰减加权适配新客群\"、\"复核指标并总结\"。\n"
        "注意：你**只决定下一步调谁与高层意图**；具体产物（选哪些特征、cohort 过滤、"
        "具体训练策略、reweight/calibrate 参数）由对应专家依据其专属输入自行决定，"
        "**不要替它们决定**。\n"
        "reasoning 用一句话说明理由（审计用）。\n"
    )


def orchestrator_system(cfg: ScenarioConfig = None, include_preference: bool = True,
                        include_credit: bool = True, legacy_actions: bool = False) -> str:
    """Orchestrator system prompt：硬约束 + 偏好引导 + 路由 schema（无产物）。"""
    cfg = cfg or ScenarioConfig()
    parts = [
        "你是信贷风控模型自动刷新系统（ACRM）的 Orchestrator。",
        "你通过向 Specialist 层下发「语义动作 + 高层意图」来逐步恢复一个发生漂移的风控模型。",
        "",
        _rule_ban_list(cfg),
    ]
    if include_preference:
        parts += ["", _preference_guide()]
    parts += ["", _routing_schema(legacy_actions)]
    return "\n".join(parts)


def build_few_shot(serialized_trajectories) -> str:
    """把 top-k 历史轨迹文本组装成结构化 few-shot（Retrieval Stream）。"""
    trajs = list(serialized_trajectories or [])
    if not trajs:
        return ""
    header = "以下是历史相似刷新轨迹的推理过程，供参考（检索得到，非当前会话）：\n"
    blocks = []
    for i, t in enumerate(trajs, 1):
        blocks.append(f"--- 历史轨迹 #{i} ---\n{t}")
    return header + "\n\n".join(blocks)


def orchestrator_user(state: State, retry_msgs=None, few_shot_text: str = "",
                      history_text: str = "", credit_text: str = "",
                      legacy_actions: bool = False, advice_text: str = "") -> str:
    """Orchestrator user prompt：当前状态 + few-shot + 累计轨迹 + 信用分配 + 动作建议 + 单步指令。"""
    lines = []
    if few_shot_text:
        lines.append(few_shot_text)
        lines.append("")
    lines.append("当前状态 s(t-1)：")
    lines.append(_state_block(state))
    if credit_text:
        lines.append("")
        lines.append(credit_text)
    if advice_text:
        lines.append("")
        lines.append(advice_text)
    if history_text:
        lines.append("")
        lines.append("本会话累计轨迹（前面每步的 ⟨状态, 动作, 结果⟩，含执行后指标）：")
        lines.append(history_text)
    if retry_msgs:
        lines.append("")
        lines.append("上一次生成被规则引擎拒绝，请根据以下报错修改后重新生成：")
        for m in retry_msgs:
            lines.append(f" - {m}")
    lines.append("")
    lines.append("请输出**单步**路由计划（JSON）：下一步调哪个专家 + 高层意图；或 Terminate。")
    return "\n".join(lines)


def advice_block(stats, recommended=None) -> str:
    """v9：近期动作统计 + 确定性建议（空 stats 返回 ""；仅供参考，非强制路由）。"""
    rows = list(stats or [])
    if not rows:
        return ""
    lines = ["【近期动作统计（validation，供参考）】"]
    for s in rows:
        lines.append(f"{s['action']}" + (f"({s['mode']})" if s.get("mode") else "")
                     + f": n={s['n']}, accept={s['accepted']}/{s['n']}, "
                       f"meanΔ={s['mean_delta']:+.4f}, lastΔ={s['last_delta']:+.4f}")
    if recommended:
        lines.append(f"建议下一步动作类型：{recommended}"
                     "（基于近期统计，仅供参考，非强制）")
    return "\n".join(lines)


def _state_block(s: State) -> str:
    # 过滤掉逐特征 PSI/IV 大字典（否则撑爆 prompt）；稳定性已由 unstable_features 呈现。
    flags = {k: v for k, v in (s.flags or {}).items()
             if k not in ("psi_features", "iv_features")}
    return (
        f"scenario_id={s.scenario_id}, round={s.round}\n"
        f"KS_train={s.ks_train:.3f}, KS_oot={s.ks_oot:.3f}, PSI={s.psi_oot:.3f}, "
        f"Gap={s.gap:.3f}, AUC_oot={s.auc_oot if s.auc_oot is None else round(s.auc_oot, 4)}\n"
        f"不稳定特征(top): {_fmt_unstable(s)}\n"
        f"obs_window={s.obs_window}d, cohort_size={s.cohort_size}, "
        f"feature_count={s.feature_count}\n"
        f"flags={flags}"
    )


def _fmt_unstable(s: State) -> str:
    feats = s.unstable_features or []
    if not feats:
        return "none"
    parts = []
    for f in feats[:5]:
        if isinstance(f, dict):
            parts.append(f"{f.get('name', '?')}(PSI={f.get('psi', 0):.2f})")
        else:
            parts.append(str(f))
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# v8：信用分配摘要注入
# ---------------------------------------------------------------------------
def credit_block(entries) -> str:
    """把最近若干条 CreditEntry 渲染成 prompt 注入文本（空列表返回 ""）。"""
    rows = list(entries or [])
    if not rows:
        return ""
    lines = ["【近期信用分配（validation 决策口径）】"]
    for e in rows:
        mode = f",{e.mode}" if getattr(e, "mode", "") else ""
        tag = ""
        if getattr(e, "suppressed", False) and getattr(e, "suppress_reason", ""):
            tag = f" suppressed={e.suppress_reason}"
        lines.append(
            f"r{e.round} {e.action}{mode} Δks_val={e.delta_ks_val:+.4f} "
            f"accepted={'Y' if e.accepted else 'N'}"
            + (" rolled_back" if e.rolled_back else "") + tag)
    lines.append("提示：连续无效/负贡献的动作会被抑制；请优先选择近期有效的动作类型或换新思路。")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# v8：Adapt 专家 prompts（cohort 复用 DataSelect 语义）
# ---------------------------------------------------------------------------
def adapt_system(mode: str, cfg: ScenarioConfig = None) -> str:
    mode = str(mode or "cohort").lower()
    if mode == "cohort":
        base = data_select_system(cfg)
        return base.replace("你是 ACRM 的 Data Select 专家。",
                            "你是 ACRM 的 Adapt(cohort) 专家。")
    if mode == "reweight":
        return (
            "你是 ACRM 的 Adapt(reweight) 专家。参数由确定性流程依据 typed input 决定，"
            "你只需确认或给出 method（time_decay / density_ratio）的语义选择。"
            "只输出 JSON：{\"method\": \"time_decay|density_ratio\"}。\n"
        )
    if mode == "calibrate":
        return (
            "你是 ACRM 的 Adapt(calibrate) 专家。参数由确定性流程依据 typed input 决定，"
            "你只需确认或给出 method（prior / isotonic / platt）的语义选择。"
            "只输出 JSON：{\"method\": \"prior|isotonic|platt\"}。\n"
        )
    if mode == "adapt_train":
        return (
            "你是 ACRM 的 Adapt(adapt_train) 专家（近期窗口/近期加权训练，针对概念漂移）。\n"
            "只输出 JSON，schema：\n"
            '{"sub_method": "window|weight", "window_days": int, "window_frac": float, '
            '"half_life_days": int}\n'
            "语义：window=只用最近 N 天样本重训（window_days 与 window_frac 二选一，"
            "days 优先）；weight=保留全量样本但近期加权（half_life_days 越短越强调近期）。\n"
            "约束：window_days ≤ 最大观察窗口；切片样本量不得低于最小样本护栏；"
            "不需要的字段省略即可。\n"
        )
    return (
        "你是 ACRM 的 Adapt(adapt_train) 专家（近期窗口/增量训练，v9 实现）。"
        "当前版本为桩：请改选其他动作。\n"
    )


def adapt_user(state: State, mode: str, typed: dict = None) -> str:
    mode = str(mode or "cohort").lower()
    typed = typed or {}
    if mode == "cohort":
        return data_select_user(state, typed.get("drift_signal"),
                                typed.get("business_constraints"))
    lines = [f"当前状态：KS_val={state.ks_val if state.ks_val is not None else state.ks_oot:.3f}, "
             f"KS_train={state.ks_train:.3f}, PSI={state.psi_oot:.3f}。"]
    ds = typed.get("drift_signal") or {}
    if ds:
        lines.append(f"漂移信号：ks_base={ds.get('ks_base', 0):.3f}, "
                     f"ks_trigger={ds.get('ks_trigger', 0):.3f}, 目标={ds.get('target_ks', 0):.3f}。")
    if mode == "reweight":
        lines.append("可选 method：time_decay（近期样本加权，需 issue_d）；"
                     "density_ratio（对齐 validation 分布）。")
    if mode == "calibrate":
        lines.append("可选 method：prior（先验修正）/ isotonic（非参单调）/ platt（逻辑缩放）。")
    if mode == "adapt_train":
        lines.append("可选 sub_method：window（最近 N 天样本重训）/ weight（近期样本加权）。"
                     "window 需给 window_days 或 window_frac；weight 需给 half_life_days。")
    lines.append("请输出 method JSON。")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Specialist
# ---------------------------------------------------------------------------
def data_select_system(cfg: ScenarioConfig = None) -> str:
    """deprecated（v8 起由 Adapt(cohort) 承担；保留以兼容 legacy 与旧测试）。"""
    cfg = cfg or ScenarioConfig()
    return (
        "你是 ACRM 的 Data Select 专家。依据「漂移信号 + 业务约束」自行决定 cohort DSL"
        "（客群选择 + 观察窗口 / 表现窗口），用于调整训练分布。\n"
        "只输出 JSON，schema：\n"
        '{"obs_window": int, "perf_window": int, "cohort_filter": {...} 或 null}\n'
        "单位：obs_window 为「天」（训练集放款时间跨度）；perf_window 为「月」"
        "（样本需先成熟的月数，一般 0~24）。\n"
        f"约束：obs_window ≤ {cfg.max_obs_window_days}；cohort_filter 字段不得使用泄露列；"
        "cohort_filter 支持 and/or/not 与叶子算子 "
        "eq/neq/in/not_in/gt/gte/lt/lte/between/is_null/not_null。\n"
        "叶子示例：{\"field\": \"home_ownership\", \"op\": \"in\", \"value\": [\"MORTGAGE\"]}。\n"
        "业务铁律：**不得为提高指标而剔除受保护客群/分段**（防 reward-hacking）。\n"
    )


def data_select_user(state: State, drift_signal: dict = None,
                     business_constraints: dict = None) -> str:
    """DataSelect typed input（HR-3）：漂移诊断 + 业务约束。"""
    lines = ["【漂移信号 / 诊断】"]
    if drift_signal:
        ds = drift_signal
        lines.append(
            f"KS 从 {ds.get('ks_base', 0):.3f} 掉到 {ds.get('ks_trigger', 0):.3f}"
            f"（Δ={ds.get('delta', 0):+.3f}，相对衰减={ds.get('relative_decay', 0):.1%}）；"
            f"当前 KS_oot={ds.get('ks_oot', 0):.3f}，目标 KS≥{ds.get('target_ks', 0):.3f}。")
        lines.append(f"模型级 PSI={ds.get('psi_oot', 0):.3f}；cohort_size={ds.get('cohort_size')}，"
                     f"obs_window={ds.get('obs_window')}d。")
        drifting = ds.get("drifting_features") or []
        if drifting:
            desc = ", ".join(f"{d.get('name')}(PSI={d.get('psi', 0):.2f})"
                             for d in drifting[:8] if isinstance(d, dict))
            lines.append(f"漂移特征(top)：{desc}")
        segs = ds.get("affected_segments") or []
        if segs:
            lines.append(f"疑似受影响客群/分段：{segs}")
    else:
        lines.append(f"KS_oot={state.ks_oot:.3f}, PSI={state.psi_oot:.3f}, "
                     f"obs_window={state.obs_window}d, cohort_size={state.cohort_size}。")
    lines.append("")
    lines.append("【业务硬约束】")
    bc = business_constraints or {}
    protected = bc.get("protected_segments") or []
    if protected:
        lines.append(f"受保护客群（不得剔除）：{protected}")
    lines.append(f"obs_window 上限：{bc.get('max_obs_window_days')} 天；禁止泄露列。")
    lines.append("")
    lines.append("请据此输出用于下一轮训练的 cohort DSL JSON。")
    return "\n".join(lines)


# 常见 Lending Club 列的业务语义（HR-3：FeatureSelect 需要列义而非光列名）
_FEATURE_SEMANTICS = {
    "loan_amnt": "借款金额", "funded_amnt": "实际放款金额", "int_rate": "利率",
    "installment": "月供", "grade": "信用等级", "sub_grade": "信用子等级",
    "emp_length": "工作年限", "home_ownership": "房屋所有权", "annual_inc": "年收入",
    "verification_status": "收入核验状态", "purpose": "借款用途", "dti": "债务收入比",
    "delinq_2yrs": "近2年逾期次数", "earliest_cr_line": "最早信用开户时间",
    "fico_range_low": "FICO下限", "fico_range_high": "FICO上限",
    "inq_last_6mths": "近6月查询次数", "open_acc": "开放账户数", "pub_rec": "公共记录数",
    "revol_bal": "循环余额", "revol_util": "循环额度使用率", "total_acc": "总账户数",
    "mort_acc": "房贷账户数", "acc_open_past_24mths": "近24月新开账户",
    "avg_cur_bal": "平均当前余额", "bc_open_to_buy": "银行卡可用额度",
    "bc_util": "银行卡使用率", "chargeoff_within_12_mths": "12月内坏账核销",
    "collections_12_mths_ex_med": "12月内催收(除医疗)", "mths_since_last_delinq": "距上次逾期月数",
    "mths_since_last_record": "距上次公共记录月数", "pub_rec_bankruptcies": "破产记录",
    "term": "期限", "issue_d": "放款月份", "loan_status": "还款状态(标签,禁止入模)",
}


def describe_feature(name: str) -> str:
    n = str(name)
    if n in _FEATURE_SEMANTICS:
        return _FEATURE_SEMANTICS[n]
    low = n.lower()
    if "fico" in low:
        return "FICO 信用分相关"
    if "int_rate" in low or "rate" in low:
        return "利率相关"
    if "dti" in low:
        return "债务收入比相关"
    if "util" in low:
        return "额度使用率相关"
    if "delinq" in low or "dpd" in low or "late" in low:
        return "逾期/违约历史相关"
    if "inc" in low:
        return "收入相关"
    if "bal" in low or "amnt" in low or "loan" in low:
        return "金额/余额相关"
    if "acc" in low or "revol" in low:
        return "账户/循环信用相关"
    if any(k in low for k in ("total_pymnt", "recover", "collection_recovery",
                              "last_fico", "out_prncp", "total_rec")):
        return "还款表现类(泄露,禁止入模)"
    return ""


def feature_catalog_text(catalog_features, max_items: int = 240) -> str:
    feats = list(catalog_features or [])
    shown = feats[:max_items]
    lines = []
    for f in shown:
        sem = describe_feature(f)
        lines.append(f"- {f}" + (f"：{sem}" if sem else ""))
    if len(feats) > max_items:
        lines.append(f"...（其余 {len(feats) - max_items} 列从略）")
    return "\n".join(lines)


def feature_select_system() -> str:
    return (
        "你是 ACRM 的 Feature Select 专家。基于「业务要求 + 当前模型特征(含 SHAP) + 全量特征目录」"
        "对当前特征集做**增量调整**。\n"
        "硬边界：只能「选/筛」已有特征，不能「造」新特征；不得提名任何泄露列。\n"
        "稳定性由后续 Feature Filter（依据 PSI）把关；你负责结合业务语义 + SHAP 做取舍。\n"
        "只输出 JSON（**增量，不要全量**）：\n"
        '{"drop": ["当前模型里要移除的列", ...], "add": ["目录里尚未使用、要新增的列", ...]}\n'
        "规则：\n"
        "- drop 只能来自「当前模型特征」；add 只能来自「全量目录中未使用」的特征。\n"
        "- 目标：稳定性优先下提升 OOT 泛化；优先移除 SHAP 低/冗余/高漂移特征，谨慎新增。\n"
        '- 若无需调整，输出 {"drop": [], "add": []}。\n'
    )


def feature_select_user(state: State, catalog_features, biz_req: dict = None,
                        current_features=None, shap: dict = None) -> str:
    """FeatureSelect typed input（HR-3）：业务要求 + 特征目录（[使用中] 附 SHAP）。

    为避免推理模型 token 预算被超长 prompt 吃光而返回空 content，这里**只列一次**
    特征目录（不单独重复当前特征），[使用中] 的特征附 mean|SHAP| 与业务语义。
    """
    catalog = list(catalog_features or [])
    current = list(current_features or [])
    used = set(current)
    shap = shap or {}
    total = sum(float((v or {}).get("mean_abs", 0.0)) for v in shap.values())
    lines = []
    if biz_req:
        lines.append("【业务要求 biz req】")
        if biz_req.get("intent"):
            lines.append(f"意图：{biz_req['intent']}")
        if biz_req.get("goal"):
            lines.append(f"目标：{biz_req['goal']}")
        if biz_req.get("constraints"):
            lines.append(f"约束：{biz_req['constraints']}")
    else:
        lines.append(f"当前漂移状态：KS_oot={state.ks_oot:.3f}, PSI={state.psi_oot:.3f}。")
    lines.append("")
    lines.append(f"【特征目录（共 {len(catalog)} 列；[使用中] 为当前模型已用，附 mean|SHAP|）】")
    seen = set()
    # 使用中的特征按 |SHAP| 降序排在前面（便于模型识别低贡献项）
    for f in sorted(current, key=lambda x: -float((shap.get(x) or {}).get("mean_abs", 0.0))):
        v = shap.get(f)
        sem = describe_feature(f)
        val = (f"mean|SHAP|={float(v.get('mean_abs', 0.0)):.4f}"
               f"（带符号={float(v.get('mean_signed', 0.0)):+.4f}）") if v else "SHAP 不可用"
        lines.append(f"- [使用中] {f}：{val}" + (f"；{sem}" if sem else ""))
        seen.add(f)
    for f in catalog:
        if f in seen:
            continue
        sem = describe_feature(f)
        lines.append(f"- {f}" + (f"；{sem}" if sem else ""))
    lines.append("")
    lines.append(f"【SHAP 汇总】当前特征数={len(current)}；SHAP 总和（Σ mean|SHAP|）={total:.4f}")
    lines.append("")
    lines.append('请输出**增量** JSON：{"drop": [...], "add": [...]}（不要全量）。')
    return "\n".join(lines)


def train_strategist_system() -> str:
    return (
        "你是 ACRM 的 Train Strategist 专家。依据「评估反馈（含历次尝试与样本量）」给出"
        "**语义级**训练意图（不吐具体超参数值）。\n"
        "只输出 JSON，schema：{\"strategy\": \"" + ' / '.join(STRATEGY_ENUM) + "\"}。\n"
        "语义：base=默认；high_regularization=抗过拟合/优先泛化；"
        "generalization=中度正则压低 Gap；more_capacity=更强拟合（仅护栏允许、且样本充足时）。\n"
    )


def train_strategist_user(state: State, feedback: str = "", prior_attempts=None,
                          sample_sizes: dict = None, feature_count: int = None) -> str:
    """TrainStrategist typed input（HR-3）：Eval. feedback（含纵向尝试历史 + 样本量）。"""
    lines = [f"当前状态：KS_train={state.ks_train:.3f}, KS_oot={state.ks_oot:.3f}, "
             f"Gap={state.gap:.3f}, PSI={state.psi_oot:.3f}。"]
    if feature_count is not None:
        lines.append(f"当前特征数：{feature_count}。")
    if sample_sizes:
        lines.append(f"样本量：{sample_sizes}。")
    if prior_attempts:
        lines.append("历次训练策略尝试及效果（避免重复无效策略）：")
        for a in prior_attempts[-6:]:
            lines.append(
                f"- strategy={a.get('strategy')}: KS_train={_f(a.get('ks_train'))}, "
                f"KS_oot={_f(a.get('ks_oot'))}, Gap={_f(a.get('gap'))}, PSI={_f(a.get('psi_oot'))}")
    if feedback:
        lines.append(f"上一轮评估反馈：{feedback}")
    lines.append("请输出语义训练策略 JSON。")
    return "\n".join(lines)


def _f(v) -> str:
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return "?"


def explanation_system() -> str:
    return (
        "你是 ACRM 的 Explanation 专家。把结构化指标报告（含 SHAP 特征贡献）提炼成自然语言状态 s_t"
        "（只输出 s_t 的自然语言描述，不要输出完整三元组、不要输出 JSON）。\n"
    )


def explanation_user(report: MetricReport, shap: dict = None) -> str:
    r = report
    psi_feats = r.psi_features or {}
    top_psi = sorted(psi_feats.items(), key=lambda kv: -kv[1])[:5]
    psi_desc = ", ".join(f"{k}={v:.2f}" for k, v in top_psi) if top_psi else "无"
    lines = [
        f"指标报告：KS_train={r.ks_train:.3f}, KS_oot={r.ks_oot:.3f}, "
        f"PSI_oot={r.psi_oot:.3f}, Gap={r.gap:.3f}, AUC_oot={r.auc_oot:.4f}。",
        f"逐特征 PSI(top5)：{psi_desc}。",
        f"样本量：{r.sample_sizes}。",
    ]
    if shap:
        top_shap = sorted(shap.items(), key=lambda kv: -kv[1].get("mean_abs", 0.0))[:5]
        desc = ", ".join(
            f"{k}(|SHAP|={v.get('mean_abs', 0):.3f},方向={'正向' if v.get('mean_signed', 0) >= 0 else '负向'})"
            for k, v in top_shap)
        lines.append(f"SHAP 特征贡献(top5)：{desc}。")
    lines.append("请用自然语言总结当前模型健康状态 s_t。")
    return "\n".join(lines)
