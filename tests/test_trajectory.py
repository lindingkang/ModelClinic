"""轨迹序列化（FR-15，附录 E.4 格式）。"""
import pytest

from src.acrm.types import (Trajectory, Step, State, Action, Outcome,
                            DriftTrigger, AgentType, TrajectoryResult)
from src.acrm.memory.trajectory import serialize_trajectory, save_trajectory, load_trajectory


def _traj():
    return Trajectory(
        scenario_id="cash_loan_behavioral",
        trigger=DriftTrigger(ks_base=0.412, ks_trigger=0.371, delta=-0.041,
                             psi_trigger=0.14, date="2016-01-01"),
        steps=[Step(
            round=1,
            state=State(ks_oot=0.371, psi_oot=0.14,
                        unstable_features=[{"name": "fico_mean", "psi": 0.16}],
                        obs_window=180, cohort_size=52340),
            action=Action(agent=AgentType.DATA_SELECT, intent="shorten_window",
                          config={"obs_window": 90}),
            outcome=Outcome(sample_size_delta=-4227, detail="New cohort size: 48,113 (-8.1%)."),
        )],
        result=TrajectoryResult.CONVERGED,
    )


def test_serialize_format():
    txt = serialize_trajectory(_traj())
    assert "[SCENARIO] cash_loan_behavioral" in txt
    assert "[DRIFT_TRIGGER]" in txt
    assert "KS dropped from 0.412 to 0.371" in txt
    assert "[ROUND 1]" in txt
    assert "<STATE>" in txt
    assert "<ACTION>" in txt
    assert "<OUTCOME>" in txt
    assert "[RESULT] CONVERGED" in txt


def test_roundtrip(tmp_path):
    traj = _traj()
    p = tmp_path / "t.json"
    save_trajectory(traj, p)
    loaded = load_trajectory(p)
    assert loaded.scenario_id == traj.scenario_id
    assert loaded.trigger.ks_base == pytest.approx(0.412)
    assert len(loaded.steps) == 1
    assert loaded.result == TrajectoryResult.CONVERGED