"""集中管理全部 prompt 模板（TRD §4.8 / §4.9）。

所有模板函数化、可审计：同一输入必然产出同一 prompt（除少数动态格式化外无随机性），
供 `audit` 落盘 `llm_request` 复用。规则流禁令、偏好引导、JSON schema 约束在此唯一维护。
"""
from __future__ import annotations

from src.acrm.types import State, MetricReport, ScenarioConfig

# 动作枚举（与 types.AgentType 值一致）
ACTION_ENUM = ["DataSelect", "FeatureSelect", "FeatureFilter",
               "TrainStrategist", "Terminate"]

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


def _output_schema() -> str:
    return (
        "每次只输出**单步**行动计划（不要一次性规划全轨迹），且必须输出如下 JSON：\n"
        '{"action": "<enum>", "config": {...}, "reasoning": "..."}\n'
        f"action 取值：{' / '.join(ACTION_ENUM)}。\n"
        "config 字段按动作类型：\n"
        ' - DataSelect: {"obs_window": int, "perf_window": int, '
        '"cohort_filter": {递归过滤JSON} 或 null}\n'
        ' - FeatureSelect: {"features": ["列名", ...]}\n'
        ' - FeatureFilter: {}\n'
        ' - TrainStrategist: {"strategy": "' + ' / '.join(STRATEGY_ENUM) + '"}\n'
        ' - Terminate: {}\n'
        "reasoning 用一句话说明理由（审计用）。\n"
    )


def orchestrator_system(cfg: ScenarioConfig = None, include_preference: bool = True) -> str:
    """Orchestrator system prompt：硬约束 + 偏好引导 + JSON schema。

    `include_preference` 为 False 时（消融 Rules Only / Rules+Retrieval 档）不含
    Alignment 的偏好引导（no-DPO surrogate），保证流开关口径一致。
    """
    cfg = cfg or ScenarioConfig()
    parts = [
        "你是信贷风控模型自动刷新系统（ACRM）的 Orchestrator。",
        "你通过向 Specialist 层下发「语义动作」来逐步恢复一个发生漂移的风控模型。",
        "",
        _rule_ban_list(cfg),
    ]
    if include_preference:
        parts += ["", _preference_guide()]
    parts += ["", _output_schema()]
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
                      history_text: str = "") -> str:
    """Orchestrator user prompt：当前状态 + 检索 few-shot + 累计轨迹 + 单步指令。"""
    lines = []
    if few_shot_text:
        lines.append(few_shot_text)
        lines.append("")
    lines.append("当前状态 s(t-1)：")
    lines.append(_state_block(state))
    if history_text:
        lines.append("")
        lines.append("本会话累计轨迹（前面已执行的动作与结果）：")
        lines.append(history_text)
    if retry_msgs:
        lines.append("")
        lines.append("上一次生成被规则引擎拒绝，请根据以下报错修改后重新生成：")
        for m in retry_msgs:
            lines.append(f" - {m}")
    lines.append("")
    lines.append("请输出**单步**行动计划（JSON）或 Terminate。")
    return "\n".join(lines)


def _state_block(s: State) -> str:
    return (
        f"scenario_id={s.scenario_id}, round={s.round}\n"
        f"KS_train={s.ks_train:.3f}, KS_oot={s.ks_oot:.3f}, PSI={s.psi_oot:.3f}, "
        f"Gap={s.gap:.3f}, AUC_oot={s.auc_oot if s.auc_oot is None else round(s.auc_oot, 4)}\n"
        f"不稳定特征(top): {_fmt_unstable(s)}\n"
        f"obs_window={s.obs_window}d, cohort_size={s.cohort_size}, "
        f"feature_count={s.feature_count}\n"
        f"flags={s.flags}"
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
# Specialist
# ---------------------------------------------------------------------------
def data_select_system(cfg: ScenarioConfig = None) -> str:
    cfg = cfg or ScenarioConfig()
    return (
        "你是 ACRM 的 Data Select 专家。根据漂移信号生成可审计的 cohort DSL"
        "（客群选择 + 观察窗口），用于调整训练分布。\n"
        "只输出 JSON，schema：\n"
        '{"obs_window": int, "perf_window": int, "cohort_filter": {...} 或 null}\n'
        "单位：obs_window 为「天」（训练集放款时间跨度）；perf_window 为「月」"
        "（样本需先成熟的月数，一般 0~24）。\n"
        f"约束：obs_window ≤ {cfg.max_obs_window_days}；cohort_filter 字段不得使用泄露列；"
        "cohort_filter 支持 and/or/not 与叶子算子 "
        "eq/neq/in/not_in/gt/gte/lt/lte/between/is_null/not_null。\n"
        "叶子示例：{\"field\": \"home_ownership\", \"op\": \"in\", \"value\": [\"MORTGAGE\"]}。\n"
    )


def data_select_user(state: State) -> str:
    return (
        f"当前漂移状态：KS_oot={state.ks_oot:.3f}, PSI={state.psi_oot:.3f}, "
        f"obs_window={state.obs_window}d, cohort_size={state.cohort_size}。\n"
        "请输出用于下一轮训练的 cohort DSL JSON。"
    )


def feature_select_system() -> str:
    return (
        "你是 ACRM 的 Feature Select 专家。从给定 feature catalog 中提名候选特征。\n"
        "硬边界：只能「选/筛」已有特征，不能「造」新特征；不得提名任何泄露列。\n"
        "只输出 JSON，schema：{\"features\": [\"列名\", ...]}。\n"
    )


def feature_select_user(state: State, catalog_features) -> str:
    feats = list(catalog_features or [])
    preview = ", ".join(feats) if len(feats) <= 300 else ", ".join(feats[:300]) + " ..."
    return (
        f"当前漂移状态：KS_oot={state.ks_oot:.3f}, PSI={state.psi_oot:.3f}。\n"
        f"候选 catalog（共 {len(feats)} 列）：{preview}\n"
        "请提名你认为对恢复性能且稳定性较好的候选特征 JSON。"
    )


def train_strategist_system() -> str:
    return (
        "你是 ACRM 的 Train Strategist 专家。根据评估反馈给定**语义级**训练意图"
        "（不吐具体超参数值）。\n"
        "只输出 JSON，schema：{\"strategy\": \"" + ' / '.join(STRATEGY_ENUM) + "\"}。\n"
        "语义：base=默认；high_regularization=抗过拟合/优先泛化；"
        "generalization=中度正则压低 Gap；more_capacity=更强拟合（仅护栏允许时）。\n"
    )


def train_strategist_user(state: State, feedback: str = "") -> str:
    lines = [f"当前状态：KS_train={state.ks_train:.3f}, KS_oot={state.ks_oot:.3f}, "
             f"Gap={state.gap:.3f}, PSI={state.psi_oot:.3f}。"]
    if feedback:
        lines.append(f"上一轮评估反馈：{feedback}")
    lines.append("请输出语义训练策略 JSON。")
    return "\n".join(lines)


def explanation_system() -> str:
    return (
        "你是 ACRM 的 Explanation 专家。把结构化指标报告提炼成自然语言状态 s_t"
        "（只输出 s_t 的自然语言描述，不要输出完整三元组、不要输出 JSON）。\n"
    )


def explanation_user(report: MetricReport) -> str:
    r = report
    psi_feats = r.psi_features or {}
    top_psi = sorted(psi_feats.items(), key=lambda kv: -kv[1])[:5]
    psi_desc = ", ".join(f"{k}={v:.2f}" for k, v in top_psi) if top_psi else "无"
    return (
        f"指标报告：KS_train={r.ks_train:.3f}, KS_oot={r.ks_oot:.3f}, "
        f"PSI_oot={r.psi_oot:.3f}, Gap={r.gap:.3f}, AUC_oot={r.auc_oot:.4f}。\n"
        f"逐特征 PSI(top5)：{psi_desc}。\n"
        f"样本量：{r.sample_sizes}。\n"
        "请用自然语言总结当前模型健康状态 s_t。"
    )