"""Algorithm 1 主循环（FR-13 / FR-14，TRD §4.8）。

骨架固定、决策自适应：逐步闭环（执行一步 → 拿真实 o_t → 更新 s_t → 塞回 LLM），
非一次性规划全轨迹。四阶段 + 双终止（LLM 主动 TERMINATE / 客观双达标）+ 转人工。

控制流铁律：Specialists 只与 Orchestrator 通信，彼此绝不直连。
"""
from __future__ import annotations

import logging
from datetime import datetime

from config import settings
from src.acrm.types import (State, Action, Outcome, Step, Trajectory, Plan,
                            AgentType, DriftTrigger, ScenarioConfig, TrajectoryResult,
                            to_dict)
from src.acrm import agents
from src.acrm.agents import Specialist
from src.acrm.knowledge import rules, alignment, fusion
from src.acrm.knowledge.retrieval import RetrievalStream
from src.acrm.llm import prompts
from src.acrm.llm.client import LlmClient, extract_json
from src.acrm.memory.trajectory import save_trajectory
from src.acrm import audit


class Orchestrator:
    """主循环（Algorithm 1）。"""

    def __init__(self, scenario: ScenarioConfig = None, trigger: DriftTrigger = None,
                 frame=None, catalog_features=None, train_window=None, oot_window=None,
                 subset_size=None, client=None, retrieval_stream=None, seed=None):
        self.scenario = scenario or ScenarioConfig()
        self.trigger = trigger or DriftTrigger()
        self.frame = frame
        self.catalog_features = catalog_features
        self.train_window = train_window
        self.oot_window = oot_window
        self.subset_size = subset_size if subset_size is not None else settings.EVAL_SUBSET_SIZE
        self.seed = seed if seed is not None else settings.SEED

        self.client = client or LlmClient()
        self._retrieval_stream = retrieval_stream
        self._agents = {}

        # 运行时工作内存（shared dict，Specialist 通过它读取/回写，彼此不直连）
        self.context: dict = {}
        self.traj: Trajectory = None

        # 本轮的 LLM 审计痕迹
        self.last_llm_request = None
        self.last_llm_response = None
        self.last_llm_content = None
        self.last_model_switched = False

        # best 追踪（用于跑满 Tmax / 转人工时返回最优模型）
        self.best_report = None
        self.best_state = None
        self.best_score = float("-inf")

        # BUG-3：触发时刻的初始 Gap（target_met 里要求泛化不劣化）
        self._initial_gap = None
        # BUG-1：本轮 best-of-N 候选评分审计痕迹
        self.last_bon_candidates = []

    # ------------------------------------------------------------------
    # Phase 0：加载上下文 -> s0
    # ------------------------------------------------------------------
    def load_context(self) -> State:
        """加载数据 / 特征 / 基线模型，构造 s0 与工作内存。"""
        from src.acrm.data import loader, feature_engineering, drift

        if self.frame is None:
            raw = loader.load_modeling_frame()
            if self.subset_size and self.subset_size > 0:
                raw = _stratified_sample(raw, self.subset_size, self.seed)
            self.frame, self.catalog_features = feature_engineering.build_catalog(raw)

        if self.catalog_features is None:
            self.catalog_features = [c for c in self.frame.columns if c not in ("issue_d", "y", "loan_status")]

        cat_features = list(self.catalog_features)

        train_df, oot_df = self._split_windows()

        # 基线模型（无 agent、原始特征、base 策略）
        valid_df = None
        if len(train_df) >= 50:
            valid_df = train_df.sample(frac=0.2, random_state=self.seed)
        from src.acrm.models import lgbm
        from src.acrm.agents.model_eval import compute_metrics
        model, info = lgbm.train(train_df, cat_features, "y", valid_df=valid_df, strategy="base")
        report = compute_metrics(model, train_df, oot_df, cat_features)
        if valid_df is not None:
            report.sample_sizes["valid"] = len(valid_df)

        # 校准触发值（以本次真实计算的指标为准）
        self.trigger = DriftTrigger(
            ks_base=report.ks_train,
            ks_trigger=report.ks_oot,
            delta=report.ks_train - report.ks_oot,
            psi_trigger=report.psi_oot,
            date=self.trigger.date or str(self.oot_window[0] if self.oot_window else ""),
        )
        # BUG-3：记录触发时刻的初始 Gap，供 target_met 判「泛化是否劣化」。
        self._initial_gap = report.gap

        obs_days = _window_days(self.train_window)
        s0 = State(
            scenario_id=self.scenario.scenario_id,
            round=0,
            ks_train=report.ks_train, ks_oot=report.ks_oot,
            psi_oot=report.psi_oot, gap=report.gap, auc_oot=report.auc_oot,
            unstable_features=_top_unstable(report.psi_features, self.scenario.feature_psi_threshold),
            obs_window=obs_days,
            cohort_size=len(train_df),
            feature_count=len(cat_features),
            flags={"ks_delta": self.trigger.delta},
        )

        self.context = {
            "cfg": self.scenario,
            "state": s0,
            "trigger": self.trigger,
            "frame": self.frame,
            "pool_df": train_df,                  # 训练窗口整体（cohort 过滤前）
            "cutoff": _end_ts(self.train_window),
            "train_df": train_df,
            "oot_df": oot_df,
            "valid_df": valid_df,
            "catalog_features": cat_features,
            "feature_cols": list(cat_features),
            "nominated_features": list(cat_features),
            "model": model,
            "strategy": "base",
            "report": report,
            "cohort_spec": {"obs_window": obs_days, "perf_window": None, "cohort_filter": None},
            "psi_features": report.psi_features,
            "iv_features": report.iv_features,
            "feedback": "",
        }
        self._record_best(report, s0)
        return s0

    def _refit_and_eval(self) -> None:
        """用当前 cohort/特征/策略重训模型并刷新 MetricReport。

        论文中 DataSelect / FeatureFilter 等每个数据或特征动作都会产出 updated metrics
        （"preliminary KS"），本方法承担这一职责：在数据/特征动作后调用。
        """
        from src.acrm.models import lgbm
        from src.acrm.agents.model_eval import compute_metrics

        train_df = self.context.get("train_df")
        oot_df = self.context.get("oot_df")
        if train_df is None or oot_df is None:
            return
        if len(train_df) < 2 or train_df["y"].nunique() < 2:
            # 空/单一类别 cohort：不训练，置诊断标志（护栏 MIN_SAMPLE 会拦截）
            self.context["refit_skipped"] = True
            return
        feature_cols = list(self.context.get("feature_cols") or self.catalog_features or [])
        strategy = self.context.get("strategy", "base")
        model, _ = lgbm.train(train_df, feature_cols, "y",
                              valid_df=self.context.get("valid_df"), strategy=strategy)
        report = compute_metrics(model, train_df, oot_df, feature_cols)
        if self.context.get("valid_df") is not None:
            report.sample_sizes["valid"] = len(self.context["valid_df"])
        self.context["model"] = model
        self.context["report"] = report
        self.context["psi_features"] = report.psi_features
        self.context["iv_features"] = report.iv_features

    def _split_windows(self):
        from src.acrm.data.drift import filter_window
        if self.train_window is None and self.oot_window is None:
            train_df = self.context.get("pool_df") if self.context else None
            oot_df = self.context.get("oot_df") if self.context else None
            if train_df is not None:
                return train_df, oot_df
            # 无窗口信息：用最近一半做训练，后续一半做 OOT
            issue = self.frame["issue_d"]
            q50 = issue.quantile(0.7)
            train_df = self.frame[issue <= q50].reset_index(drop=True)
            oot_df = self.frame[issue > q50].reset_index(drop=True)
            return train_df, oot_df
        train_df = filter_window(self.frame, *self.train_window)
        oot_df = filter_window(self.frame, *self.oot_window)
        return train_df, oot_df

    # ------------------------------------------------------------------
    # Phase 1：Knowledge Synthesis（三流 prompt 组装 + LLM）
    # ------------------------------------------------------------------
    def _fusion_ctx(self) -> dict:
        report = self.context.get("report")
        return {
            "cfg": self.scenario,
            "psi_features": self.context.get("psi_features", {}) or {},
            "current_features": self.context.get("feature_cols", []) or [],
            "sample_sizes": report.sample_sizes if report else None,
            "best_of_n": getattr(self.scenario, "best_of_n", 1) or 1,
            "use_best_of_n": bool(self.scenario.use_alignment
                                  and self.scenario.best_of_n > 1),
        }

    def _generate_plan(self, state: State, retry_msgs=None):
        """Orchestrator_fn：组装三流 prompt，调 LLM，解析为 Plan。

        返回 `(Plan, score)`：best-of-N 开启（Full 档且 N>1）时为该候选计算偏好分
        （no-DPO surrogate 方案 A：模拟滚动评估）；否则 score 为 None。fusion 据此 select_best。
        """
        cfg = self.scenario
        few_shot_text = ""
        if cfg.use_retrieval:
            stream = self.retrieval_stream
            if stream is not None:
                few_shot_text = prompts.build_few_shot(stream.retrieve_texts(state))
        history_text = self._history_text()

        system = prompts.orchestrator_system(cfg, include_preference=cfg.use_alignment)
        user = prompts.orchestrator_user(state, retry_msgs=retry_msgs,
                                         few_shot_text=few_shot_text,
                                         history_text=history_text)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]

        rec = self.client.chat_record(messages)
        self.last_llm_request = messages
        self.last_llm_response = rec.get("raw_response")
        self.last_llm_content = rec.get("content", "")
        self.last_model_switched = rec.get("model_switched", False)

        data = extract_json(self.last_llm_content)
        if not isinstance(data, dict):
            raise ValueError("LLM 输出无法解析为合法 JSON（无 {..} 结构）")
        plan = self._plan_from_dict(data)

        score = None
        if self._use_best_of_n():
            score = self._score_candidate(plan, state)
        return plan, score

    def _use_best_of_n(self) -> bool:
        return bool(self.scenario.use_alignment and self.scenario.best_of_n > 1)

    def _bon_record(self, plan: Plan, score, violations) -> dict:
        """best-of-N 候选审计记录（BUG-1 审计要求）。"""
        return {
            "action": plan.action.value,
            "config": _brief(plan.config),
            "reasoning": (plan.reasoning or "")[:200],
            "score": score,
            "violations": list(violations or [])[:5],
        }

    def _score_candidate(self, plan: Plan, state) -> float:
        """best-of-N 候选偏好评分（no-DPO surrogate，方案 A：模拟滚动评估）。

        流程：先在 Rule Stream validate；通过的候选「克隆 context（copy.deepcopy）→
        delegate 执行 → _refit_and_eval → alignment.score(report, trigger)」得出偏好分；
        评分结束丢弃克隆、恢复原 context，绝不污染主状态。违规/无法评估返回 None。
        """
        import copy

        violations = rules.validate(plan, self._fusion_ctx())
        if violations:
            self.last_bon_candidates.append(
                self._bon_record(plan, None, [v.message for v in violations]))
            return None

        saved = self.context
        cloned = copy.deepcopy(saved)
        # 清掉旧 model/report，保证评分反映的是「本候选」执行后的结果，而非上一轮的陈旧指标。
        cloned["model"] = None
        cloned["report"] = None
        cloned["refit_skipped"] = False
        self.context = cloned
        try:
            action = self.parse_action(plan)
            self.delegate(action)
            if action.agent in (AgentType.DATA_SELECT, AgentType.FEATURE_SELECT,
                                AgentType.FEATURE_FILTER):
                self._refit_and_eval()
            report = cloned.get("report")
            if report is None or cloned.get("refit_skipped"):
                self.last_bon_candidates.append(
                    self._bon_record(plan, None, ["模拟执行未产出有效 MetricReport"]))
                return None
            sc = alignment.score(report, self.trigger.ks_trigger, self.scenario.align_weights)
            self.last_bon_candidates.append(self._bon_record(plan, sc, []))
            return sc
        finally:
            self.context = saved

    def _plan_from_dict(self, data: dict) -> Plan:
        action = _coerce_agent(data.get("action"))
        if action == AgentType.UNKNOWN:
            # BUG-8：不把未知动作静默当成 TERMINATE，改抛可重试异常交由 fusion re-prompt。
            raise ValueError(f"LLM 输出了无法识别的 action={data.get('action')!r}，请严格按 schema 输出。")
        config = data.get("config") if isinstance(data.get("config"), dict) else {}
        reasoning = str(data.get("reasoning", ""))
        return Plan(action=action, config=config, reasoning=reasoning)

    @property
    def retrieval_stream(self) -> RetrievalStream:
        if self._retrieval_stream is None:
            self._retrieval_stream = RetrievalStream()
        return self._retrieval_stream

    def _history_text(self) -> str:
        if self.traj is None or not self.traj.steps:
            return ""
        lines = []
        for s in self.traj.steps:
            lines.append(f"Round {s.round}: {s.action.agent.value} -> {s.outcome.detail}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Phase 2：解析动作 + 派发
    # ------------------------------------------------------------------
    def parse_action(self, plan: Plan) -> Action:
        intended = {
            AgentType.DATA_SELECT: "adjust_cohort",
            AgentType.FEATURE_SELECT: "select_features",
            AgentType.FEATURE_FILTER: "filter_features",
            AgentType.TRAIN_STRATEGIST: (plan.config or {}).get("strategy", "train"),
            AgentType.TERMINATE: "terminate",
        }.get(plan.action, "")
        if plan.action == AgentType.TRAIN_STRATEGIST:
            intended = (plan.config or {}).get("strategy", "base")
        return Action(agent=plan.action, intent=intended, config=plan.config,
                      raw=self.last_llm_content)

    def _agent_for(self, agent: AgentType) -> Specialist:
        if agent not in self._agents:
            cls = {
                AgentType.DATA_SELECT: agents.DataSelectAgent,
                AgentType.FEATURE_SELECT: agents.FeatureSelectAgent,
                AgentType.FEATURE_FILTER: agents.FeatureFilterAgent,
                AgentType.TRAIN_STRATEGIST: agents.TrainStrategistAgent,
                AgentType.MODEL_EVAL: agents.ModelEvalAgent,
                AgentType.EXPLANATION: agents.ExplanationAgent,
            }.get(agent)
            if cls is None:
                raise ValueError(f"无对应 Specialist: {agent}")
            self._agents[agent] = cls(client=self.client)
        return self._agents[agent]

    def delegate(self, action: Action) -> Outcome:
        self.context["config"] = action.config
        specialist = self._agent_for(action.agent)
        return specialist.execute(self.context)

    # ------------------------------------------------------------------
    # Phase 3 / 4：状态更新 + 双终止
    # ------------------------------------------------------------------
    def update_state(self, prev: State, outcome: Outcome) -> State:
        report = self.context.get("report")
        cfg = self.scenario
        if report is not None:
            ks_train, ks_oot, psi_oot, gap = report.ks_train, report.ks_oot, report.psi_oot, report.gap
            auc_oot = report.auc_oot
            unstable = _top_unstable(report.psi_features, cfg.feature_psi_threshold)
        else:
            ks_train, ks_oot, psi_oot, gap = prev.ks_train, prev.ks_oot, prev.psi_oot, prev.gap
            auc_oot = prev.auc_oot
            unstable = prev.unstable_features

        cohort_spec = self.context.get("cohort_spec") or {}
        obs_window = int(cohort_spec.get("obs_window") if cohort_spec.get("obs_window") is not None
                         else prev.obs_window)
        feat_cols = self.context.get("feature_cols") or []

        state = State(
            scenario_id=prev.scenario_id,
            round=prev.round + 1,
            ks_train=float(ks_train), ks_oot=float(ks_oot),
            psi_oot=float(psi_oot), gap=float(gap), auc_oot=auc_oot,
            unstable_features=unstable,
            obs_window=obs_window,
            cohort_size=len(self.context.get("train_df", [])),
            feature_count=len(feat_cols),
            flags=dict(prev.flags or {}),
        )
        state.flags["ks_delta"] = float(self.trigger.ks_base - state.ks_oot) if self.trigger else 0.0
        nl = self.context.get("nl_summary")
        if nl:
            state.flags["nl_summary"] = nl
        state.flags["guardrails_ok"] = self.check_guardrails(state)
        state.flags["target_met"] = self.target_met(state)
        return state

    def check_guardrails(self, state: State) -> bool:
        """客观护栏校验：特征 PSI + 观察窗口 + 最小样本 + 泄露（缺一不可）。"""
        v = list(rules.validate_state(state, self.scenario))
        report = self.context.get("report")
        if report and report.sample_sizes:
            ss = report.sample_sizes
            for grp, label in (("good", "好样本"), ("bad", "坏样本")):
                n = ss.get(grp)
                if n is not None and int(n) < self.scenario.min_sample_per_segment:
                    from src.acrm.types import GuardrailViolation, RuleType
                    v.append(GuardrailViolation(
                        rule=RuleType.MIN_SAMPLE,
                        message=f"Rejected: {label}仅 {int(n)} < {self.scenario.min_sample_per_segment}。",
                        detail={"segment": grp, "count": int(n)}))
        return len(v) == 0

    def target_met(self, state: State) -> bool:
        """目标达标：OOT KS 相对触发点恢复 且 PSI < 阈值 且泛化不劣化。

        BUG-3：`target_ks_recovery_min` 默认为 0.0 时门限过弱，子集重校准触发点可能被
        baseline 过拟合放大（ks_trigger 虚高反而容易「恢复」）。故额外要求：
        当前 Gap 不得劣于触发时刻的初始 Gap（泛化不劣化），并把 `target_ks_recovery_min`
        改为可通过 env/config（settings.TARGET_KS_RECOVERY_MIN / scenario profile）配置。
        """
        recovered = state.ks_oot >= self.trigger.ks_trigger + self.scenario.target_ks_recovery_min
        stable = state.psi_oot < self.scenario.psi_threshold
        init_gap = self._initial_gap
        not_degraded = (init_gap is None) or (state.gap <= init_gap + 1e-9)
        return bool(recovered and stable and not_degraded)

    def _record_best(self, report, state: State) -> None:
        if report is None:
            return
        sc = alignment.score(report, self.trigger.ks_trigger, self.scenario.align_weights)
        if sc > self.best_score:
            self.best_score = sc
            self.best_report = report
            self.best_state = state

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def run(self, scenario: ScenarioConfig = None, trigger: DriftTrigger = None) -> Trajectory:
        if scenario is not None:
            self.scenario = scenario
        if trigger is not None:
            self.trigger = trigger

        state = self.load_context()
        self.traj = Trajectory(scenario_id=self.scenario.scenario_id,
                               trigger=self.trigger, steps=[],
                               result=TrajectoryResult.TMAX_EXCEEDED)

        for t in range(1, self.scenario.tmax + 1):
            self.context["state"] = state

            # Phase 1: Knowledge Synthesis
            print(f"[round {t}/{self.scenario.tmax}] Phase 1: 知识综合（LLM 决策中，约 30~90s）…",
                  flush=True)
            self.last_bon_candidates = []
            try:
                plan = fusion.generate_then_validate(state, self._fusion_ctx(), self._generate_plan)
            except fusion.FusionFailed as fe:
                state.flags["guardrails_ok"] = False
                state.flags["target_met"] = False
                state.flags["fusion_failed"] = str(fe)
                self.traj.result = TrajectoryResult.HUMAN_HANDOVER
                break

            if self.last_bon_candidates:
                print(f"  best-of-N 候选评分: "
                      f"{[c['score'] for c in self.last_bon_candidates]}", flush=True)
            print(f"  计划: action={plan.action.value}, "
                      f"config={_brief(plan.config)}", flush=True)
            if plan.reasoning:
                print(f"  理由: {plan.reasoning[:120]}", flush=True)

            # LLM 主动 TERMINATE
            if plan.action == AgentType.TERMINATE:
                gk = self.check_guardrails(state)
                tm = self.target_met(state)
                print(f"  TERMINATE：guardrails_ok={gk}, target_met={tm}", flush=True)
                if gk and tm:
                    self.traj.result = TrajectoryResult.TERMINATED
                else:
                    self.traj.result = TrajectoryResult.HUMAN_HANDOVER
                break

            # Phase 2: Action Execution
            a_t = self.parse_action(plan)
            print(f"  执行 {a_t.agent.value} …", flush=True)
            o_t = self.delegate(a_t)
            print(f"  结果: {o_t.detail[:140]}", flush=True)

            # 数据/特征动作之后重拟合+重评估，让状态真正反映本步产出（对齐论文
            # "每次 DataSelect/FeatureFilter 都给出 preliminary KS" 的闭环）。
            if a_t.agent in (AgentType.DATA_SELECT, AgentType.FEATURE_SELECT,
                             AgentType.FEATURE_FILTER):
                self._refit_and_eval()

            # Phase 3: Memory & Update
            step = Step(round=t, state=state, action=a_t, outcome=o_t)
            self.traj.steps.append(step)
            audit.persist_round(
                self.scenario.scenario_id, t, state, a_t, o_t,
                llm_request=self.last_llm_request,
                llm_response=self.last_llm_response,
                violations=[],
                model_switched=self.last_model_switched,
                extra={"best_of_n_candidates": self.last_bon_candidates} if self.last_bon_candidates else None,
            )

            s_t = self.update_state(state, o_t)
            print(f"  更新后: KS_train={s_t.ks_train:.3f}, KS_oot={s_t.ks_oot:.3f}, "
                  f"PSI={s_t.psi_oot:.3f}, gap={s_t.gap:.3f} | "
                  f"guardrails_ok={s_t.flags.get('guardrails_ok')}, "
                  f"target_met={s_t.flags.get('target_met')}", flush=True)

            # 记录最优（相对触发点的 no-DPO 复合评分）
            if self.context.get("report") is not None:
                self._record_best(self.context["report"], s_t)

            # Phase 4: Termination Check
            if s_t.flags.get("guardrails_ok") and s_t.flags.get("target_met"):
                self.traj.result = TrajectoryResult.CONVERGED
                state = s_t
                break

            state = s_t
        else:
            # 跑满 Tmax：返回最优模型；若从未训练出模型则转人工
            self.traj.result = (TrajectoryResult.TMAX_EXCEEDED if self.best_report is not None
                                else TrajectoryResult.HUMAN_HANDOVER)

        self._finalize()
        return self.traj

    def _finalize(self) -> None:
        """落盘轨迹；把本次轨迹写回检索记忆供后续复用。"""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = settings.LOGS_DIR / self.scenario.scenario_id / f"trajectory_{ts}.json"
        save_trajectory(self.traj, path)
        if self.scenario.use_retrieval and self.traj.steps:
            try:
                self.retrieval_stream.add_trajectory(self.traj, traj_id=self.scenario.scenario_id)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _brief(config: dict, max_keys: int = 8) -> dict:
    """把 config 精简展示（截断大字段，便于进度打印）。"""
    if not isinstance(config, dict):
        return config
    out = {}
    for k, v in config.items():
        if isinstance(v, str) and len(v) > 60:
            v = v[:60] + "…"
        elif isinstance(v, (list, tuple)) and len(v) > max_keys:
            v = list(v[:max_keys]) + [f"…({len(v)}项)"]
        out[k] = v
    return out


def _coerce_agent(name) -> AgentType:
    if isinstance(name, AgentType):
        return name
    s = str(name or "").strip().lower()
    mapping = {
        "dataselect": AgentType.DATA_SELECT,
        "data_select": AgentType.DATA_SELECT,
        "featureselect": AgentType.FEATURE_SELECT,
        "feature_select": AgentType.FEATURE_SELECT,
        "featurefilter": AgentType.FEATURE_FILTER,
        "feature_filter": AgentType.FEATURE_FILTER,
        "trainstrategist": AgentType.TRAIN_STRATEGIST,
        "train_strategist": AgentType.TRAIN_STRATEGIST,
        "modeleval": AgentType.MODEL_EVAL,
        "model_eval": AgentType.MODEL_EVAL,
        "explanation": AgentType.EXPLANATION,
        "terminate": AgentType.TERMINATE,
        "term": AgentType.TERMINATE,
    }
    if s in mapping:
        return mapping[s]
    # BUG-8：未知动作不再静默映射为 TERMINATE，改用 UNKNOWN 哨兵 + 日志告警，交由上游处理。
    logging.getLogger(__name__).warning("无法识别的 action=%r，返回 UNKNOWN（不做终止判定）", name)
    return AgentType.UNKNOWN


def _top_unstable(psi_features: dict, threshold: float, k: int = 8) -> list:
    if not psi_features:
        return []
    items = sorted(psi_features.items(), key=lambda kv: -kv[1])
    unstable = [{"name": n, "psi": float(p)} for n, p in items if float(p) >= threshold]
    if len(unstable) >= k:
        return unstable[:k]
    return [{"name": n, "psi": float(p)} for n, p in items[:k]]


def _stratified_sample(df, n: int, seed: int = 42):
    n = int(n)
    if len(df) <= n:
        return df.reset_index(drop=True)
    good = df[df["y"] == 0]
    bad = df[df["y"] == 1]
    ng = int(round(n * (1.0 - (df["y"] == 1).mean())))
    nb = n - ng
    ng = min(ng, len(good))
    nb = min(nb, len(bad))

    def take(d, k):
        return d.sample(n=k, random_state=seed) if k < len(d) else d

    import pandas as pd
    return pd.concat([take(good, ng), take(bad, nb)]).sample(
        frac=1.0, random_state=seed).reset_index(drop=True)


def _window_days(window) -> int:
    if not window:
        return 0
    try:
        from src.acrm.data.drift import parse_date
        return int((parse_date(window[1]) - parse_date(window[0])).days)
    except Exception:
        return 0


def _end_ts(window):
    if not window:
        return None
    from src.acrm.data.drift import parse_date
    return parse_date(window[1])