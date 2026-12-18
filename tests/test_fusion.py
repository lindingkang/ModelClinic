"""Stream Fusion generate-then-validate + best-of-N 选择（BUG-1）。"""
from src.acrm.types import Plan, AgentType, ScenarioConfig, State
from src.acrm.knowledge.fusion import generate_then_validate


def _plans():
    return [
        Plan(action=AgentType.TRAIN_STRATEGIST, config={"strategy": "base"}),
        Plan(action=AgentType.TRAIN_STRATEGIST, config={"strategy": "generalization"}),
        Plan(action=AgentType.TRAIN_STRATEGIST, config={"strategy": "high_regularization"}),
    ]


def _fake(pairs):
    it = iter(pairs)

    def fn(state, retry_msgs):
        return next(it)

    return fn


def test_best_of_n_selects_argmax():
    # best-of-N 真正按偏好分选优（取 argmax），而不是取首个合规候选
    plans = _plans()
    scores = [1.0, 3.0, 2.0]
    cfg = ScenarioConfig(use_alignment=True, best_of_n=3)
    ctx = {"cfg": cfg, "best_of_n": 3, "use_best_of_n": True}
    chosen = generate_then_validate(
        State(scenario_id="s"), ctx, _fake(list(zip(plans, scores))))
    assert chosen is plans[1]
    assert chosen.score == 3.0


def test_best_of_n_excludes_invalid_candidate():
    # 违规候选被剔除后，仍在剩余合规章里按 score 取 argmax
    plans = _plans()
    leaky = Plan(action=AgentType.FEATURE_SELECT, config={"features": ["total_pymnt"]})
    all_plans = [leaky, plans[0], plans[1], plans[2]]
    scores = [999.0, 1.0, 3.0, 2.0]   # leaky 分数再高也不能当选
    cfg = ScenarioConfig(use_alignment=True, best_of_n=4)
    ctx = {"cfg": cfg, "best_of_n": 4, "use_best_of_n": True}
    chosen = generate_then_validate(
        State(scenario_id="s"), ctx, _fake(list(zip(all_plans, scores))))
    assert chosen is plans[1]
    assert chosen.score == 3.0


def test_no_best_of_n_takes_first_plan():
    # N=1 时等同关闭，取唯一合规候选且不依赖 score
    plans = _plans()
    cfg = ScenarioConfig(use_alignment=True, best_of_n=1)
    ctx = {"cfg": cfg, "best_of_n": 1, "use_best_of_n": False}
    chosen = generate_then_validate(
        State(scenario_id="s"), ctx, _fake([(plans[0], None)]))
    assert chosen is plans[0]
    assert chosen.score is None