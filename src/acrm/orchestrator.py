"""Algorithm 1 主循环（FR-13 / FR-14，TRD §4.8）。

骨架固定、决策自适应：逐步闭环（执行一步 → 拿真实 o_t → 更新 s_t → 塞回 LLM），
非一次性规划全轨迹。四阶段 + 双终止（LLM 主动 TERMINATE / 客观双达标）+ 转人工。

控制流铁律：Specialists 只与 Orchestrator 通信，彼此绝不直连。
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

from config import settings
from src.acrm.types import (State, Action, Outcome, Step, Trajectory, Plan,
                            AgentType, DriftTrigger, ScenarioConfig, TrajectoryResult,
                            CreditEntry, Recipe, ReweightSpec, CalibrationSpec,
                            credit_entry_to_dict, recipe_to_dict, to_dict)
from src.acrm import agents
from src.acrm.agents import Specialist
from src.acrm.knowledge import rules, alignment, fusion
from src.acrm.knowledge.retrieval import RetrievalStream, MemoryManager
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
        self._memory = None            # HR-4：长期 SAO 记忆（懒创建）
        self._warmed = False
        self._agents = {}

        # 运行时工作内存（shared dict，Specialist 通过它读取/回写，彼此不直连）
        self.context: dict = {}
        self.traj: Trajectory = None

        # 本轮的 LLM 审计痕迹
        self.last_llm_request = None
        self.last_llm_response = None
        self.last_llm_content = None
        self.last_model_switched = False
        self.last_model_used = settings.LLM_MODEL

        # best 追踪（用于跑满 Tmax / 转人工时返回最优模型）
        self.best_report = None
        self.best_state = None
        self.best_score = float("-inf")

        # ---- v8：可信评测 + 最小闭环控制器 ----
        self.v8_enabled = bool(getattr(settings, "V8_ENABLED", True))
        self.legacy_actions = bool(getattr(settings, "LEGACY_ACTIONS", False))
        self.best_snapshot: dict | None = None      # best-on-validation 快照
        self.credit_log: list = []                  # list[CreditEntry]
        self.rollback_count = 0
        self.rounds_since_best = 0
        self.test_eval_done = False                 # INV-3：test 只评一次
        self.final_test_report = None               # v8：finalize 的 test MetricReport
        self.test_meta: dict = {}                   # {val_window, test_window, ...}
        self.stall_counts: dict = {}                # (action, mode) -> 连续空转次数
        self.banned_keys: set = set()               # 重复负贡献动作键

        # HR-8：事件/生产口径的原始触发信号（用于 TargetMet 目标 KS，避免被重校准污染）
        self._baseline_trigger = None
        # BUG-3：触发时刻的初始 Gap（历史兼容保留，HR-8 起不再作收敛闸门）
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

        # v8：OOT 时间切分 → validation（决策）+ test（封存，仅 finalize 一次）。
        val_df, test_df, split_meta = self._split_oot(oot_df)
        self.test_meta = split_meta

        # 基线模型（无 agent、原始特征、base 策略）
        valid_df = None
        if len(train_df) >= 50:
            valid_df = train_df.sample(frac=0.2, random_state=self.seed)
        from src.acrm.models import lgbm
        from src.acrm.agents.model_eval import compute_eval_report
        model, info = lgbm.train(train_df, cat_features, "y", valid_df=valid_df, strategy="base")
        report = compute_eval_report(model, train_df, val_df, cat_features,
                                     eval_name="val")
        if valid_df is not None:
            report.sample_sizes["valid"] = len(valid_df)

        # HR-8：先记住事件/生产口径的原始触发信号，再重校准（重校准仅用于评分与观测，
        # 不作 TargetMet 的目标基准）。
        orig_trigger = self.trigger
        if orig_trigger is not None and getattr(orig_trigger, "ks_base", 0.0) > 1e-9:
            self._baseline_trigger = orig_trigger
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
        flags0 = _state_flags(report, self.trigger, obs_days)
        s0 = State(
            scenario_id=self.scenario.scenario_id,
            round=0,
            ks_train=report.ks_train, ks_oot=report.ks_oot,
            psi_oot=report.psi_oot, gap=report.gap, auc_oot=report.auc_oot,
            unstable_features=_top_unstable(report.psi_features, self.scenario.feature_psi_threshold),
            obs_window=obs_days,
            cohort_size=len(train_df),
            feature_count=len(cat_features),
            flags=flags0,
            ks_val=report.ks_val,
        )

        self.context = {
            "cfg": self.scenario,
            "state": s0,
            "trigger": self.trigger,
            "frame": self.frame,
            "pool_df": train_df,                  # 训练窗口整体（cohort 过滤前）
            "cutoff": _end_ts(self.train_window),
            "train_df": train_df,
            # v8：决策口径 = validation（context["oot_df"] 统一指向决策集，
            # 专家/评估代码零改动即获得 val 语义）；test 单独封存。
            "oot_df": val_df,
            "val_df": val_df,
            "test_df": test_df,
            "split_meta": split_meta,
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
            # HR-3/HR-4 运行期工作记忆：typed inputs 与纵向尝试历史
            "train_attempts": [],
            "shap": {},
            # v8：recipe 相关字段（快照/回滚的核心）
            "reweight_spec": ReweightSpec(),
            "calibration_spec": CalibrationSpec(),
            "calibrator": None,
            "sample_weight": None,
            "prefilter": {},
            "adapt_mode": "",
            "adapt_train_spec": {},
        }
        self._refresh_typed_inputs(s0)
        self._record_best(report, s0)
        self.best_snapshot = self._snapshot()     # v8：基线即初始 best-on-validation
        return s0

    def _refit_and_eval(self) -> None:
        """用当前 cohort/特征/策略/权重重训模型并刷新 MetricReport（validation 口径）。

        论文中 DataSelect / FeatureFilter 等每个数据或特征动作都会产出 updated metrics
        （"preliminary KS"），本方法承担这一职责：在数据/特征动作后调用。
        v8：evaluation 集为 validation（context["oot_df"] 已指向决策集）；
        sample_weight（Adapt/reweight）随重训生效。
        """
        from src.acrm.models import lgbm
        from src.acrm.agents.model_eval import compute_eval_report

        train_df = self.context.get("train_df")
        eval_df = self.context.get("oot_df")
        if train_df is None or eval_df is None:
            return
        if len(train_df) < 2 or train_df["y"].nunique() < 2:
            # 空/单一类别 cohort：不训练，置诊断标志（护栏 MIN_SAMPLE 会拦截）
            self.context["refit_skipped"] = True
            return
        feature_cols = list(self.context.get("feature_cols") or self.catalog_features or [])
        strategy = self.context.get("strategy", "base")
        # HR-7：preliminary 必须与 TrainStrategist 用**同一训练口径**（同树预算/同策略），
        # 否则 fast(80树) 与正式(500树) 的 gap 差异会误导决策（见 docs/长跑分析）。
        model, _ = lgbm.train(train_df, feature_cols, "y",
                              valid_df=self.context.get("valid_df"), strategy=strategy,
                              sample_weight=self.context.get("sample_weight"))
        report = compute_eval_report(model, train_df, eval_df, feature_cols,
                                     eval_name="val")
        if self.context.get("valid_df") is not None:
            report.sample_sizes["valid"] = len(self.context["valid_df"])
        self.context["model"] = model
        self.context["report"] = report
        self.context["psi_features"] = report.psi_features
        self.context["iv_features"] = report.iv_features
        self.context["sample_sizes"] = report.sample_sizes
        self.context["shap"] = {}

    def _split_oot(self, oot_df):
        """v8（TRD_v8 §8.1）：OOT 按 issue_d 时间切分 → (val_df, test_df, meta)。

        - 样本不足 / 无 issue_d / 任一集单类 → 折叠回全量 validation（test_available=False）。
        - 稳定排序（mergesort）保证同日样本顺序确定；val 在前、test 在后。
        """
        meta = {"val_frac": float(getattr(settings, "OOT_VAL_FRAC", 0.5)),
                "test_available": False}
        if oot_df is None:
            return None, None, meta
        if not self.v8_enabled:
            return oot_df, None, meta
        n = len(oot_df)
        min_split = int(getattr(settings, "OOT_MIN_SPLIT", 200))
        if n < 2 * min_split or "issue_d" not in oot_df.columns:
            return oot_df, None, meta
        df = oot_df.sort_values("issue_d", kind="mergesort").reset_index(drop=True)
        n_val = int(round(n * float(settings.OOT_VAL_FRAC)))
        n_val = max(min_split, min(n_val, n - min_split))
        val_df = df.iloc[:n_val].reset_index(drop=True)
        test_df = df.iloc[n_val:].reset_index(drop=True)
        if val_df["y"].nunique() < 2 or test_df["y"].nunique() < 2:
            return oot_df, None, meta
        meta.update({
            "test_available": True,
            "val_size": int(len(val_df)), "test_size": int(len(test_df)),
            "val_end": str(val_df["issue_d"].max()),
            "test_start": str(test_df["issue_d"].min()),
        })
        return val_df, test_df, meta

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

    def _produce_plan(self, state: State):
        """生成单步计划（v8：credit 注入 + canonical 化 + 空转/负贡献抑制 + legacy 兜底）。

        实验模式下，若 LLM 在未达标时想 Terminate，则再提示其继续
        （`ScenarioConfig.continue_on_unmet_terminate=True`）。最多重提示 REPROMPT_MAX 次。
        """
        terminate_hint = ("目标 KS 与护栏尚未同时达成，禁止此时 Terminate；"
                          "请给出下一步可执行的专家动作（FeatureSelect/TrainStrategist/"
                          "Adapt 之一）。")
        retries = 0
        while True:
            extra = [terminate_hint] if retries else None

            def _fn(s, r, _extra=extra):
                msgs = list(r or [])
                if _extra:
                    msgs += _extra
                return self._generate_plan(s, msgs or None)

            plan = fusion.generate_then_validate(state, self._fusion_ctx(), _fn)

            # 未达标时禁止提前终止（continue_on_unmet_terminate 语义，HR-8 保持）
            if plan.action == AgentType.TERMINATE:
                gk = self.check_guardrails(state)
                tm = self.target_met(state)
                if ((gk and tm)
                        or not getattr(self.scenario, "continue_on_unmet_terminate", False)
                        or retries >= settings.REPROMPT_MAX):
                    return plan
                retries += 1
                print(f"  未达标但 LLM 想终止 → 再提示继续（第 {retries} 次）", flush=True)
                continue

            plan = self._canonicalize_plan(plan)

            reason = None
            plan, reason = self._apply_stall_suppression(plan)
            if reason is None:
                return plan
            retries += 1
            if retries > settings.REPROMPT_MAX:
                fallback = self._fallback_plan(plan, reason)
                if fallback is not None:
                    return fallback
                return plan
            print(f"  动作被抑制（{reason}）→ 重新提示（第 {retries} 次）", flush=True)

    def _canonicalize_plan(self, plan: Plan) -> Plan:
        """v8（TRD_v8 §11.2）：旧动作名 → canonical（Adapt / FeatureSelect / 内部）。"""
        if self.legacy_actions or not self.v8_enabled:
            return plan
        if plan.action == AgentType.DATA_SELECT:
            plan.action = AgentType.ADAPT
            plan.config = {"mode": "cohort", **{k: v for k, v in (plan.config or {}).items()
                                                if k != "mode"}}
        elif plan.action == AgentType.FEATURE_FILTER:
            plan.action = AgentType.FEATURE_SELECT
            plan.config = {"mode": "prefilter", **(plan.config or {})}
        elif plan.action in (AgentType.MODEL_EVAL, AgentType.EXPLANATION):
            # 内部能力：改为 validation 上的重评估动作（不产生独立空转步的语义）
            plan.action = AgentType.ADAPT
            plan.config = {"mode": "calibrate", **(plan.config or {})}
        return plan

    def _action_mode(self, plan: Plan) -> str:
        if plan.action == AgentType.ADAPT:
            return str((plan.config or {}).get("mode") or "cohort")
        if plan.action == AgentType.FEATURE_SELECT:
            return str((plan.config or {}).get("mode") or "full")
        return ""

    def _normalize_params(self, plan: Plan) -> dict:
        """信用键用的参数白名单（纯函数）。"""
        cfg = plan.config or {}
        if plan.action == AgentType.ADAPT:
            mode = self._action_mode(plan)
            keys = {"cohort": ("obs_window", "perf_window", "mode"),
                    "reweight": ("method", "half_life_days", "clip", "mode"),
                    "calibrate": ("method", "target_prevalence", "threshold", "mode"),
                    "adapt_train": ("sub_method", "window_days", "window_frac",
                                    "half_life_days", "mode")}.get(mode, ("mode",))
        elif plan.action == AgentType.TRAIN_STRATEGIST:
            keys = ("strategy",)
        elif plan.action == AgentType.FEATURE_SELECT:
            keys = ("mode",)
        else:
            keys = tuple(sorted(cfg.keys()))
        return {k: cfg[k] for k in keys if k in cfg}

    def _credit_key(self, plan: Plan) -> tuple:
        return (plan.action.value, self._action_mode(plan),
                json.dumps(self._normalize_params(plan), sort_keys=True, ensure_ascii=False))

    def _apply_stall_suppression(self, plan: Plan):
        """确定性抑制（TRD_v8 §7.2）：重复负贡献 → banned；连续空转 → stalled。"""
        if not self.v8_enabled:
            return plan, None
        key = self._credit_key(plan)
        if key in self.banned_keys:
            return plan, "repeat_negative"
        if self.stall_counts.get(key, 0) >= int(getattr(settings, "STALL_PATIENCE", 2)):
            return plan, "stalled"
        return plan, None

    def _fallback_plan(self, suppressed: Plan, reason: str):
        """重提示耗尽后的确定性兜底（TRD_v8 §7.2）。"""
        mode = self._action_mode(suppressed)
        if suppressed.action == AgentType.ADAPT and mode in ("reweight", "calibrate"):
            alt = "calibrate" if mode == "reweight" else "reweight"
            if self.stall_counts.get((AgentType.ADAPT.value, alt), 0) < int(
                    getattr(settings, "STALL_PATIENCE", 2)):
                print(f"  兜底：Adapt(mode={alt})", flush=True)
                return Plan(action=AgentType.ADAPT, config={"mode": alt},
                            intent=f"被抑制动作的确定性兜底（{reason}）", reasoning=reason)
        print(f"  兜底失败 → TrainStrategist(base)", flush=True)
        return Plan(action=AgentType.TRAIN_STRATEGIST, config={"strategy": "base"},
                    intent=f"被抑制动作的确定性兜底（{reason}）", reasoning=reason)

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
        credit_text = self._credit_text()
        advice_text = self._advice_text()

        system = prompts.orchestrator_system(cfg, include_preference=cfg.use_alignment,
                                             legacy_actions=self.legacy_actions)
        user = prompts.orchestrator_user(state, retry_msgs=retry_msgs,
                                         few_shot_text=few_shot_text,
                                         history_text=history_text,
                                         credit_text=credit_text,
                                         legacy_actions=self.legacy_actions,
                                         advice_text=advice_text)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]

        # HR-5：best-of-N 开启时用较高温度制造候选多样性（否则恒为 0→候选全同）。
        temperature = settings.LLM_CANDIDATE_TEMPERATURE if self._use_best_of_n() else 0.0
        rec = self.client.chat_record(messages, temperature=temperature)
        self.last_llm_request = messages
        self.last_llm_response = rec.get("raw_response")
        self.last_llm_content = rec.get("content", "")
        self.last_model_switched = rec.get("model_switched", False)
        self.last_model_used = rec.get("model", self.last_model_used)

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
        if plan.action == AgentType.TERMINATE:
            return None  # Terminate 无可执行产物，不参与偏好评分
        violations = rules.validate(plan, self._fusion_ctx())
        if violations:
            self.last_bon_candidates.append(
                self._bon_record(plan, None, [v.message for v in violations]))
            return None

        saved = self.context
        # HR-7：浅拷贝足够——专家以「替换」方式更新 train_df/feature_cols/report，
        # 不做就地修改；仅 train_attempts 为就地 append，需单独复制，避免污染主状态。
        cloned = dict(saved)
        if isinstance(cloned.get("train_attempts"), list):
            cloned["train_attempts"] = list(cloned["train_attempts"])
        # 清掉旧 model/report，保证评分反映的是「本候选」执行后的结果，而非上一轮的陈旧指标。
        cloned["model"] = None
        cloned["report"] = None
        cloned["refit_skipped"] = False
        cloned["state"] = state
        self.context = cloned
        try:
            action = self.parse_action(plan)
            self.delegate(action)
            if action.agent in (AgentType.DATA_SELECT, AgentType.FEATURE_SELECT,
                                AgentType.FEATURE_FILTER, AgentType.ADAPT):
                if action.agent != AgentType.ADAPT or self._action_mode(plan) in (
                        "", "cohort", "reweight", "adapt_train"):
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
        intent = str(data.get("intent", "") or "")
        reasoning = str(data.get("reasoning", ""))
        return Plan(action=action, intent=intent, config=config, reasoning=reasoning)

    @property
    def retrieval_stream(self) -> RetrievalStream:
        if self._retrieval_stream is None:
            self._retrieval_stream = RetrievalStream()
        return self._retrieval_stream

    @property
    def memory(self) -> MemoryManager:
        """HR-4：长期 SAO 记忆的唯一入口。"""
        if self._memory is None:
            self._memory = MemoryManager(self.retrieval_stream)
        return self._memory

    def _warmup_memory(self) -> None:
        if self._warmed:
            return
        self._warmed = True
        if not (self.scenario.use_retrieval and settings.RETRIEVAL_WARMUP):
            return
        try:
            self.memory.load()
            self.memory.warmup()
        except Exception:
            pass

    def _history_text(self) -> str:
        """HR-4/HR-7：序列化**完整 ⟨s,a,o⟩**（含每步执行后指标），不再压成一行摘要。"""
        if self.traj is None or not self.traj.steps:
            return ""
        steps = self.traj.steps
        blocks = []
        for i, st in enumerate(steps):
            s, a, o = st.state, st.action, st.outcome
            intent = f" | intent={a.intent}" if getattr(a, "intent", "") else ""
            post = _post_metrics(st, steps[i + 1] if i + 1 < len(steps) else None)
            lines = [
                f"Round {st.round}:",
                f"  s(t-1): KS_train={s.ks_train:.3f}, KS_oot={s.ks_oot:.3f}, "
                f"PSI={s.psi_oot:.3f}, Gap={s.gap:.3f}, cohort={s.cohort_size}, "
                f"feat={s.feature_count}",
                f"  a(t): {a.agent.value}{intent}",
                f"  o(t): {o.detail}{_outcome_metrics(o)}",
            ]
            if post:
                lines.append(f"  → 执行后: {post}")
            blocks.append("\n".join(lines))
        return "\n".join(blocks)

    # ------------------------------------------------------------------
    # Phase 2：解析动作 + 派发
    # ------------------------------------------------------------------
    def parse_action(self, plan: Plan) -> Action:
        # HR-2：Action.intent 承载 Orchestrator 的**高层语义意图**（非具体产物）。
        intent = (plan.intent or "").strip()
        if not intent:
            intent = {
                AgentType.ADAPT: "adapt_distribution",
                AgentType.DATA_SELECT: "adjust_cohort",
                AgentType.FEATURE_SELECT: "select_features",
                AgentType.FEATURE_FILTER: "filter_features",
                AgentType.TRAIN_STRATEGIST: "train",
                AgentType.MODEL_EVAL: "evaluate",
                AgentType.EXPLANATION: "explain",
                AgentType.TERMINATE: "terminate",
            }.get(plan.action, "")
        return Action(agent=plan.action, intent=intent, config=plan.config,
                      raw=self.last_llm_content)

    def _agent_for(self, agent: AgentType) -> Specialist:
        if agent not in self._agents:
            cls = {
                AgentType.ADAPT: agents.AdaptAgent,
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
        self._prepare_typed_inputs(action)
        # v8：ModelEval / Explanation 内部化（canonical 模式下不再作为独立动作执行）。
        if (not self.legacy_actions and self.v8_enabled
                and action.agent in (AgentType.MODEL_EVAL, AgentType.EXPLANATION)):
            return self._internal_capability_outcome(action)
        specialist = self._agent_for(action.agent)
        return specialist.execute(self.context)

    def _internal_capability_outcome(self, action: Action) -> Outcome:
        """v8：ModelEval → 内部评估；Explanation → 确定性摘要（不调 LLM）。"""
        report = self.context.get("report")
        if action.agent == AgentType.MODEL_EVAL:
            m = to_dict(report) if report is not None else {}
            return Outcome(updated_metrics=m, diagnostic_flags={"evaluated": True},
                           detail="内部评估（v8）：评估已内置于每轮 refit，无独立动作开销。")
        from src.acrm.agents.explanation import summarize
        summary = summarize(report)
        self.context["nl_summary"] = summary
        return Outcome(diagnostic_flags={"explained": True}, detail=summary)

    # ------------------------------------------------------------------
    # v8：recipe 快照 / 接受-回滚 / 信用分配 / test 终评（TRD_v8 §5–§8）
    # ------------------------------------------------------------------
    def _decision_ks(self, obj) -> float:
        """决策 KS：validation 优先（ks_val），无则退回 ks_oot（legacy 别名）。"""
        if obj is None:
            return 0.0
        kv = getattr(obj, "ks_val", None)
        return float(kv) if kv is not None else float(getattr(obj, "ks_oot", 0.0) or 0.0)

    def _current_recipe(self, round_t: int = 0) -> Recipe:
        rw = self.context.get("reweight_spec") or ReweightSpec()
        cal = self.context.get("calibration_spec") or CalibrationSpec()
        return Recipe(
            recipe_id=f"r{round_t}",
            round=int(round_t),
            cohort_spec=dict(self.context.get("cohort_spec") or {}),
            reweight=rw if isinstance(rw, ReweightSpec) else ReweightSpec(),
            feature_cols=list(self.context.get("feature_cols") or []),
            strategy=str(self.context.get("strategy") or "base"),
            calibration=cal if isinstance(cal, CalibrationSpec) else CalibrationSpec(),
            prefilter=dict(self.context.get("prefilter") or {}),
            adapt_train=dict(self.context.get("adapt_train_spec") or {}),
        )

    _SNAPSHOT_FIELDS = ("train_df", "feature_cols", "nominated_features", "strategy",
                        "cohort_spec", "reweight_spec", "calibration_spec", "calibrator",
                        "sample_weight", "prefilter", "adapt_mode",
                        "adapt_train_spec",
                        "psi_features", "iv_features", "sample_sizes",
                        "model", "report")

    def _snapshot(self) -> dict:
        """快照（TRD_v8 §6.1）：浅引用即可——专家以「替换」方式更新 context 字段。

        注意：`train_attempts` / `state` / `shap` 是纵向日志而非 recipe，**不进入快照**，
        回滚后保留（供后续轮次 typed input 与审计使用）。
        """
        snap = {k: self.context.get(k) for k in self._SNAPSHOT_FIELDS}
        snap["round"] = getattr(self.context.get("state"), "round", 0)
        return snap

    def _restore(self, snap: dict | None) -> None:
        """恢复（TRD_v8 §6.2）：整单恢复，禁止部分回滚；不触发重训（model 在快照内）。"""
        if not snap:
            return
        for k in self._SNAPSHOT_FIELDS:
            if k in snap:
                self.context[k] = snap[k]
        self.context["shap"] = {}

    def _accept_or_rollback(self, plan: Plan, ks_before: float, candidate_state=None):
        """TRD_v8 §5.3：Δks_val > ACCEPT_DELTA 且护栏通过才接受；否则整单回滚。

        返回 (accepted: bool, delta: float)。
        """
        report = self.context.get("report")
        ks_after = self._decision_ks(report)
        delta = ks_after - ks_before
        key = self._credit_key(plan)
        gk = True
        if candidate_state is not None:
            gk = bool(candidate_state.flags.get("guardrails_ok", True))
        accepted = bool(delta > float(getattr(settings, "ACCEPT_DELTA", 0.002)) and gk)
        if accepted:
            self.best_snapshot = self._snapshot()
            self.rounds_since_best = 0
            self.stall_counts[key] = 0
        else:
            self._restore(self.best_snapshot)
            self.rollback_count += 1
            self.rounds_since_best += 1
            prev = self.stall_counts.get(key, 0)
            self.stall_counts[key] = prev + 1 if abs(delta) <= float(
                getattr(settings, "ACCEPT_DELTA", 0.002)) else 0
        return accepted, delta

    def _record_credit(self, entry: CreditEntry) -> None:
        limit = int(getattr(settings, "CREDIT_LOG_LIMIT", 200))
        self.credit_log.append(entry)
        if len(self.credit_log) > limit:
            self.credit_log = self.credit_log[-limit:]
        key = (entry.action, entry.mode,
               json.dumps(entry.params, sort_keys=True, ensure_ascii=False))
        if (entry.delta_ks_val <= 0 and not entry.accepted
                and sum(1 for e in self.credit_log
                        if (e.action, e.mode, json.dumps(e.params, sort_keys=True,
                                                         ensure_ascii=False)) == key
                        and e.delta_ks_val <= 0 and not e.accepted)
                >= int(getattr(settings, "CREDIT_NEG_THRESHOLD", 2))):
            self.banned_keys.add(key)

    def _credit_text(self) -> str:
        if not self.v8_enabled:
            return ""
        limit = int(getattr(settings, "CREDIT_PROMPT_LIMIT", 8))
        return prompts.credit_block(self.credit_log[-limit:])

    # ---- v9：credit 驱动的确定性动作建议器（非强制路由，零依赖）----
    def _advice_stats(self) -> list:
        """最近 N 条 credit 按 (action, mode) 聚合；异常/空 → []。"""
        try:
            win = int(getattr(settings, "CREDIT_ADVICE_WINDOW", 20))
            rows = self.credit_log[-win:] if win > 0 else []
            agg: dict = {}
            for e in rows:
                key = (str(e.action), str(e.mode or ""))
                a = agg.setdefault(key, {"action": key[0], "mode": key[1],
                                         "n": 0, "accepted": 0,
                                         "delta_sum": 0.0, "last_delta": 0.0})
                a["n"] += 1
                a["accepted"] += int(bool(e.accepted))
                a["delta_sum"] += float(e.delta_ks_val)
                a["last_delta"] = float(e.delta_ks_val)
            out = []
            for a in agg.values():
                out.append({"action": a["action"], "mode": a["mode"],
                            "n": a["n"], "accepted": a["accepted"],
                            "accept_rate": (a["accepted"] / a["n"]) if a["n"] else 0.0,
                            "mean_delta": a["delta_sum"] / a["n"] if a["n"] else 0.0,
                            "last_delta": a["last_delta"]})
            out.sort(key=lambda x: (-x["mean_delta"], -x["n"], x["action"], x["mode"]))
            return out
        except Exception:
            return []

    def _advice_recommend(self, stats) -> str | None:
        """确定性推荐：n≥MIN_COUNT、mean_delta>0、未 banned/未 stalled；排序取第一。"""
        try:
            min_n = int(getattr(settings, "CREDIT_ADVICE_MIN_COUNT", 2))
            patience = int(getattr(settings, "STALL_PATIENCE", 2))
            for s in stats or []:
                if int(s.get("n", 0)) < min_n or float(s.get("mean_delta", 0.0)) <= 0:
                    continue
                key = (s["action"], s["mode"],
                       json.dumps({"mode": s["mode"]} if s["action"] == "Adapt" else {},
                                  sort_keys=True))
                if key in self.banned_keys:
                    continue
                stall_key = (s["action"], s["mode"])
                if self.stall_counts.get(stall_key, 0) >= patience > 0:
                    continue
                if s["action"] == "Adapt":
                    return f"Adapt(mode={s['mode'] or 'cohort'})"
                return s["action"]
            return None
        except Exception:
            return None

    def _advice_text(self) -> str:
        if (not self.v8_enabled or not getattr(settings, "V9_ENABLED", True)
                or not getattr(settings, "CREDIT_ADVICE_ENABLED", True)
                or self.legacy_actions):
            return ""
        try:
            stats = self._advice_stats()
            if not stats:
                return ""
            return prompts.advice_block(stats, self._advice_recommend(stats))
        except Exception:
            return ""

    def _finalize_test_eval(self):
        """唯一一次 test 评估（TRD_v8 §8.2，幂等）；best_report 补充双口径字段。"""
        if self.test_eval_done or not self.v8_enabled:
            return None
        self.test_eval_done = True
        test_df = self.context.get("test_df")
        train_df = self.context.get("train_df")
        feature_cols = list(self.context.get("feature_cols") or [])
        model = (self.best_snapshot or {}).get("model") or self.context.get("model")
        if test_df is None or model is None or train_df is None or len(test_df) == 0:
            self.test_meta["final"] = {"available": False}
            return None
        from src.acrm.agents.model_eval import compute_eval_report
        from src.acrm.metrics.ks import calibrated_ks
        report_test = compute_eval_report(model, train_df, test_df, feature_cols,
                                          eval_name="test")
        calibrator = (self.best_snapshot or {}).get("calibrator") or self.context.get("calibrator")
        from src.acrm.models import lgbm as _lgbm
        test_scores = _lgbm.predict(model, test_df, feature_cols)
        report_test.ks_test_calibrated = calibrated_ks(test_scores, test_df["y"].values,
                                                       calibrator)
        self.final_test_report = report_test
        # TRD_v8 §4.4：finalize 后 ks_oot 覆盖为 test 值；报告/审计优先读 ks_val/ks_test。
        br = self.best_report
        if br is not None:
            br.ks_test = report_test.ks_test
            br.auc_test = report_test.auc_test
            br.psi_test = report_test.psi_test
            br.bad_rate_test = report_test.bad_rate_test
            br.ks_test_calibrated = report_test.ks_test_calibrated
            br.ks_oot = report_test.ks_test
        st = self.best_state
        if st is not None:
            st.ks_test = report_test.ks_test
        self.test_meta["final"] = {
            "available": True,
            "ks_test": report_test.ks_test,
            "auc_test": report_test.auc_test,
            "psi_test": report_test.psi_test,
            "ks_test_calibrated": report_test.ks_test_calibrated,
            "bad_rate_test": report_test.bad_rate_test,
            "test_size": int(len(test_df)),
        }
        return report_test

    # ---- HR-3：为各专家装配自身 typed input（对齐论文 Table 1 的 Input 列）----
    def _target_ks(self) -> float:
        """场景目标 OOT KS（TargetMet 用）。

        优先级：ScenarioConfig.target_ks > 事件/生产口径原始触发点 ks_base >
        重校准基线（最后兜底）。HR-8：**不使用** load_context 重校准出的基线自身。
        """
        if getattr(self.scenario, "target_ks", None) is not None:
            return float(self.scenario.target_ks)
        bt = self._baseline_trigger
        if bt is not None and getattr(bt, "ks_base", 0.0) > 1e-9:
            return float(bt.ks_base)
        return float(self.trigger.ks_base) if self.trigger else 0.0

    def _drift_signal(self, state) -> dict:
        tr = self.trigger or DriftTrigger()
        report = self.context.get("report")
        psi_feats = (report.psi_features if report is not None
                     else self.context.get("psi_features", {})) or {}
        drifting = _top_unstable(psi_feats, self.scenario.feature_psi_threshold)
        rel = (tr.ks_base - tr.ks_trigger) / tr.ks_base if tr.ks_base > 1e-9 else 0.0
        return {
            "ks_base": tr.ks_base, "ks_trigger": tr.ks_trigger, "delta": tr.delta,
            "relative_decay": rel,
            "ks_oot": getattr(state, "ks_oot", tr.ks_trigger) if state is not None else tr.ks_trigger,
            "psi_oot": getattr(state, "psi_oot", tr.psi_trigger) if state is not None else tr.psi_trigger,
            "cohort_size": getattr(state, "cohort_size", 0) if state is not None else 0,
            "obs_window": getattr(state, "obs_window", 0) if state is not None else 0,
            "target_ks": self._target_ks(),
            "drifting_features": drifting,
            "affected_segments": [],
        }

    def _business_constraints(self) -> dict:
        return {
            "protected_segments": list(getattr(self.scenario, "protected_segments", []) or []),
            "max_obs_window_days": self.scenario.max_obs_window_days,
        }

    def _refresh_typed_inputs(self, state) -> None:
        self.context["drift_signal"] = self._drift_signal(state)
        self.context["business_constraints"] = self._business_constraints()
        self.context["biz_req"] = {
            "intent": "",
            "goal": (f"稳定优先下把 OOT KS 恢复到 ≥ {self._target_ks():.3f}，"
                     f"并保持 PSI < {self.scenario.psi_threshold:.2f}"),
            "constraints": "只选/筛已有特征、禁泄露、保护受保护客群",
        }
        report = self.context.get("report")
        if report is not None:
            self.context["sample_sizes"] = report.sample_sizes

    def _prepare_typed_inputs(self, action: Action) -> None:
        state = self.context.get("state")
        self._refresh_typed_inputs(state)
        self.context["biz_req"] = dict(self.context.get("biz_req", {}))
        self.context["biz_req"]["intent"] = action.intent or ""
        # FeatureSelect 需要「当前全量特征」的 SHAP 做增删取舍；Explanation 只需 Top-K。
        if action.agent == AgentType.FEATURE_SELECT:
            self.context["shap"] = self._compute_shap(max_features=None)
        elif action.agent == AgentType.EXPLANATION:
            self.context["shap"] = self._compute_shap()

    def _compute_shap(self, max_features: int | None = 20) -> dict:
        model = self.context.get("model")
        train_df = self.context.get("train_df")
        feature_cols = list(self.context.get("feature_cols", []) or [])
        if model is None or train_df is None or not feature_cols:
            return {}
        try:
            from src.acrm.models import lgbm
            return lgbm.shap_contributions(model, train_df, feature_cols,
                                           max_features=max_features)
        except Exception:
            return {}

    # ------------------------------------------------------------------
    # Phase 3 / 4：状态更新 + 双终止
    # ------------------------------------------------------------------
    def update_state(self, prev: State, outcome: Outcome, accepted: bool = None) -> State:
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
            ks_val=(getattr(report, "ks_val", None)
                    if report is not None else prev.ks_val),
            ks_test=prev.ks_test,
            recipe_id=getattr(prev, "recipe_id", ""),
            accepted=accepted,
            rollback_count=getattr(prev, "rollback_count", 0),
            rounds_since_best=getattr(prev, "rounds_since_best", 0),
        )
        state.flags["ks_delta"] = float(self.trigger.ks_base - state.ks_oot) if self.trigger else 0.0
        nl = self.context.get("nl_summary")
        if nl:
            state.flags["nl_summary"] = nl
        state.flags["guardrails_ok"] = self.check_guardrails(state)
        state.flags["target_met"] = self.target_met(state)
        return state

    def check_guardrails(self, state: State) -> bool:
        """客观护栏校验：特征 PSI + 模型级 PSI + 观察窗口 + 最小样本（缺一不可）。"""
        v = list(rules.validate_state(state, self.scenario))
        # HR-8：模型级(部署)PSI 是 CheckGuardrails 的硬门槛。
        if float(state.psi_oot or 0.0) >= self.scenario.psi_threshold:
            from src.acrm.types import GuardrailViolation, RuleType
            v.append(GuardrailViolation(
                rule=RuleType.MODEL_PSI,
                message=(f"Rejected: 模型级 PSI={float(state.psi_oot):.3f} "
                         f"≥ {self.scenario.psi_threshold:.2f}。"),
                detail={"psi_oot": float(state.psi_oot),
                        "threshold": self.scenario.psi_threshold}))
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
        """HR-8：严格对齐论文——TargetMet = 决策集 KS 达到场景目标 KS。

        v8：决策口径 = validation（`_decision_ks`）；`V8_ENABLED=0` 时回退 ks_oot。
        收敛 = `check_guardrails(st) and target_met(st)`（见 run() Phase 4）。
        """
        ks = self._decision_ks(state) if self.v8_enabled else float(state.ks_oot or 0.0)
        return bool(ks >= self._target_ks() - 1e-9)

    def _record_best(self, report, state: State) -> None:
        if report is None:
            return
        sc = alignment.score(report, self.trigger.ks_trigger, self.scenario.align_weights)
        # v8：validation 评分 + recipe_id tie-break（TRD_v8 §9.2）
        dec = self._decision_ks(report)
        prev_dec = self._decision_ks(self.best_report) if self.best_report is not None else -1.0
        better = dec > prev_dec + 1e-12 or (
            abs(dec - prev_dec) <= 1e-12
            and getattr(state, "recipe_id", "") > getattr(self.best_state, "recipe_id", ""))
        if not self.v8_enabled:
            better = sc > self.best_score
        if better:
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
        # HR-4：run 前暖机检索记忆（修复冷启动空索引导致 few-shot 永不生效）。
        self._warmup_memory()
        print(f"  目标 OOT KS≥{self._target_ks():.3f}；检索记忆规模={len(self.memory)}", flush=True)

        for t in range(1, self.scenario.tmax + 1):
            self.context["state"] = state

            # Phase 1: Knowledge Synthesis
            print(f"[round {t}/{self.scenario.tmax}] Phase 1: 知识综合（LLM 决策中，约 30~90s）…",
                  flush=True)
            self.last_bon_candidates = []
            try:
                plan = self._produce_plan(state)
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

            # Phase 2: Action Execution（v8：接受/回滚包裹）
            a_t = self.parse_action(plan)
            print(f"  执行 {a_t.agent.value} …", flush=True)
            ks_before = self._decision_ks(self.context.get("report"))
            o_t = self.delegate(a_t)
            print(f"  结果: {o_t.detail[:140]}", flush=True)

            # 数据/特征/适应动作之后重拟合+重评估（对齐论文"每次动作都给出 preliminary KS"）。
            needs_refit = a_t.agent in (AgentType.DATA_SELECT, AgentType.FEATURE_SELECT,
                                        AgentType.FEATURE_FILTER)
            if a_t.agent == AgentType.ADAPT and self._action_mode(plan) in (
                    "cohort", "reweight", "adapt_train"):
                needs_refit = True
            if needs_refit:
                self._refit_and_eval()

            # v8 Phase 3: 接受 / 回滚（先算 candidate state 的护栏）
            s_candidate = self.update_state(state, o_t)
            accepted, delta = (True, 0.0)
            if self.v8_enabled:
                accepted, delta = self._accept_or_rollback(plan, ks_before, s_candidate)
            else:
                # v7 语义：无回滚，但保留 accepted 字段（始终接受）
                self.best_snapshot = self._snapshot()

            mode = self._action_mode(plan)
            entry = CreditEntry(
                round=t,
                action=a_t.agent.value,
                mode=mode,
                params=self._normalize_params(plan),
                ks_val_before=float(ks_before),
                ks_val_after=float(self._decision_ks(self.context.get("report"))),
                delta_ks_val=float(delta),
                accepted=bool(accepted),
                rolled_back=bool(not accepted and self.v8_enabled),
                guardrails_ok=bool(s_candidate.flags.get("guardrails_ok", True)),
                target_met=bool(s_candidate.flags.get("target_met", False)),
                model_used=str(self.last_model_used or ""),
                eval_set="val",
            )
            self._record_credit(entry)
            recipe = self._current_recipe(t)
            print(f"  credit: Δks_val={entry.delta_ks_val:+.4f}, "
                  f"accepted={entry.accepted}"
                  + (f", rollback_count={self.rollback_count}" if not accepted else ""),
                  flush=True)

            # Phase 4: Memory & Update（回滚后 state 沿用 best 快照的指标）
            step = Step(round=t, state=state, action=a_t, outcome=o_t)
            self.traj.steps.append(step)
            extra_audit = {"credit": credit_entry_to_dict(entry),
                           "recipe": recipe_to_dict(recipe)}
            if self.last_bon_candidates:
                extra_audit["best_of_n_candidates"] = self.last_bon_candidates
            audit.persist_round(
                self.scenario.scenario_id, t, state, a_t, o_t,
                llm_request=self.last_llm_request,
                llm_response=self.last_llm_response,
                violations=[],
                model_switched=self.last_model_switched,
                model_used=self.last_model_used,
                extra=extra_audit,
            )

            s_t = s_candidate
            if not accepted and self.v8_enabled:
                # 回滚：状态指标恢复 best 快照口径（仅回写关键指标字段）
                br = self.best_report
                if br is not None:
                    s_t.ks_train, s_t.ks_oot = br.ks_train, br.ks_oot
                    s_t.psi_oot, s_t.gap = br.psi_oot, br.gap
                    s_t.ks_val = br.ks_val
                s_t.rollback_count = self.rollback_count
                s_t.accepted = False
            if accepted:
                s_t.recipe_id = recipe.recipe_id
                s_t.accepted = True
            s_t.rounds_since_best = self.rounds_since_best
            print(f"  更新后: KS_train={s_t.ks_train:.3f}, KS_val={self._decision_ks(s_t):.3f}, "
                  f"PSI={s_t.psi_oot:.3f}, gap={s_t.gap:.3f} | "
                  f"guardrails_ok={s_t.flags.get('guardrails_ok')}, "
                  f"target_met={s_t.flags.get('target_met')}", flush=True)

            # 记录最优（相对触发点的 no-DPO 复合评分）
            if self.context.get("report") is not None:
                self._record_best(self.context["report"], s_t)

            # Phase 5: Termination Check（TRD_v8 §5.2 判定优先级）
            if s_t.flags.get("guardrails_ok") and s_t.flags.get("target_met"):
                self.traj.result = TrajectoryResult.CONVERGED
                state = s_t
                break
            patience = int(getattr(settings, "PATIENCE", 5))
            if self.v8_enabled and self.rounds_since_best >= patience > 0:
                self.traj.result = TrajectoryResult.PATIENCE_STOPPED
                print(f"  patience={patience} 轮无新 best → PATIENCE_STOPPED", flush=True)
                state = s_t
                break

            state = s_t
        else:
            # 跑满 Tmax：返回最优模型；若从未训练出模型则转人工
            self.traj.result = (TrajectoryResult.TMAX_EXCEEDED if self.best_report is not None
                                else TrajectoryResult.HUMAN_HANDOVER)

        # v8：唯一一次 test 评估（幂等），再落盘
        self._finalize_test_eval()
        self._finalize()
        return self.traj

    def _finalize(self) -> None:
        """落盘轨迹；把本次轨迹写回检索记忆供后续复用。"""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = settings.LOGS_DIR / self.scenario.scenario_id / f"trajectory_{ts}.json"
        save_trajectory(self.traj, path)
        # v8：credit 日志与 test 终评结构化落盘（审计即事实，TRD_v8 §13）
        try:
            import json as _json
            sid_dir = settings.LOGS_DIR / self.scenario.scenario_id
            sid_dir.mkdir(parents=True, exist_ok=True)
            (sid_dir / "credit.jsonl").write_text(
                "\n".join(_json.dumps(credit_entry_to_dict(e), ensure_ascii=False)
                          for e in self.credit_log), encoding="utf-8")
            final = self.test_meta.get("final")
            if final is not None:
                (sid_dir / "final_test_eval.json").write_text(
                    _json.dumps({"test_eval": final, "split_meta": self.test_meta,
                                 "rollback_count": self.rollback_count,
                                 "rounds_since_best": self.rounds_since_best},
                                ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        # HR-4：会话结束，经 MemoryManager（唯一写入口）蒸馏长期 SAO 并持久化索引。
        if self.scenario.use_retrieval and self.traj.steps:
            try:
                self.memory.remember(self.traj,
                                     traj_id=f"{self.scenario.scenario_id}:{ts}")
                self.memory.save()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _top_map(d: dict, k: int) -> dict:
    if not d:
        return {}
    items = sorted(d.items(), key=lambda kv: -float(kv[1]))[:k]
    return {str(n): float(v) for n, v in items}


def _state_flags(report, trigger, obs_days: int) -> dict:
    """把逐特征 PSI/IV 与样本量压入 s_t.flags（供检索多视图编码与 typed input 复用）。"""
    flags = {"ks_delta": float(getattr(trigger, "delta", 0.0) or 0.0),
             "ks_base": float(getattr(trigger, "ks_base", 0.0) or 0.0)}
    if trigger is not None and getattr(trigger, "ks_base", 0.0) > 1e-9:
        flags["relative_decay"] = (trigger.ks_base - trigger.ks_trigger) / trigger.ks_base
    if report is not None:
        flags["psi_features"] = _top_map(report.psi_features or {}, 40)
        flags["iv_features"] = _top_map(report.iv_features or {}, 40)
        ss = report.sample_sizes or {}
        good, bad = ss.get("good"), ss.get("bad")
        if good is not None:
            flags["good"] = int(good)
        if bad is not None:
            flags["bad"] = int(bad)
        try:
            g, b = int(good or 0), int(bad or 0)
            if g + b > 0:
                flags["bad_rate"] = b / (g + b)
        except (TypeError, ValueError):
            pass
    return flags


def _fmt_metric_map(m: dict) -> str:
    def f(k, d=0.0):
        try:
            return f"{float(m.get(k, d)):.3f}"
        except (TypeError, ValueError):
            return "?"
    return (f"KS_train={f('ks_train')}, KS_oot={f('ks_oot')}, "
            f"PSI={f('psi_oot')}, Gap={f('gap')}")


def _outcome_metrics(o) -> str:
    m = getattr(o, "updated_metrics", {}) or {}
    if not m:
        return ""
    if "ks_oot" in m:
        return f" | metrics: {_fmt_metric_map(m)}"
    if "cohort_size" in m:
        return f" | cohort_size={m.get('cohort_size')}"
    if "kept_features" in m:
        return (f" | kept={len(m.get('kept_features') or [])}, "
                f"removed={len(m.get('removed_features') or [])}")
    if "nominated_features" in m:
        return f" | nominated={len(m.get('nominated_features') or [])}"
    return ""


def _post_metrics(step, next_step) -> str:
    m = getattr(step.outcome, "updated_metrics", {}) or {}
    if "ks_oot" in m:
        return _fmt_metric_map(m)
    if next_step is not None and getattr(next_step, "state", None) is not None:
        s = next_step.state
        return (f"KS_train={s.ks_train:.3f}, KS_oot={s.ks_oot:.3f}, PSI={s.psi_oot:.3f}, "
                f"Gap={s.gap:.3f}, cohort={s.cohort_size}, feat={s.feature_count}")
    return ""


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
        "adapt": AgentType.ADAPT,
        "adapt_reweight": AgentType.ADAPT,
        "adapt_calibrate": AgentType.ADAPT,
        "adapt_cohort": AgentType.ADAPT,
        "adapt_train": AgentType.ADAPT,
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