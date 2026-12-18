"""审计密钥脱敏（NFR-7）。"""
import os
import pytest

from src.acrm import audit


def test_redact_no_secret_leak(monkeypatch):
    monkeypatch.setattr(audit.settings, "LLM_API_KEY", "sk-secret-123")
    monkeypatch.setenv("KAGGLE_KEY", "kaggle-secret-999")
    text = "Authorization: Bearer sk-secret-123 ; kaggle-secret-999"
    out = audit.redact(text)
    assert "sk-secret-123" not in out
    assert "kaggle-secret-999" not in out
    assert "***" in out


def test_redact_non_string():
    assert audit.redact(None) is None
    assert audit.redact(123) == 123


def test_redact_nested_containers(monkeypatch):
    # BUG-4：redact 对嵌套 dict/list/tuple 递归脱敏
    monkeypatch.setattr(audit.settings, "LLM_API_KEY", "sk-secret-123")
    monkeypatch.setattr(audit.settings, "LLM_DS_API_KEY", "ds-secret-456")
    monkeypatch.setenv("KAGGLE_KEY", "kaggle-secret-999")
    payload = {
        "llm": "Bearer sk-secret-123",
        "nested": [
            {"ds": "ds-secret-456"},
            ("tuple", "kaggle-secret-999"),
        ],
        "num": 42,
    }
    out = audit.redact(payload)
    import json
    flat = json.dumps(out, ensure_ascii=False)
    assert "sk-secret-123" not in flat
    assert "ds-secret-456" not in flat
    assert "kaggle-secret-999" not in flat
    assert out["num"] == 42


def test_persist_round_redacts(tmp_path, monkeypatch):
    from src.acrm.types import State, Action, Outcome, AgentType
    monkeypatch.setattr(audit.settings, "LLM_API_KEY", "sk-top-secret")
    path = audit.persist_round(
        "demo", 1,
        state=State(scenario_id="demo"),
        action=Action(agent=AgentType.TERMINATE),
        outcome=Outcome(),
        llm_request=[{"role": "user", "content": "key=sk-top-secret"}],
        llm_response={"content": "sk-top-secret"},
        logs_dir=tmp_path,
    )
    assert path.exists()
    content = path.read_text(encoding="utf-8")
    assert "sk-top-secret" not in content