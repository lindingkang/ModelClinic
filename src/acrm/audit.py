"""审计轨迹落盘 + 密钥脱敏（FR-16 / NFR-7，TRD §4.10）。

- `redact(text)`：把 LLM / Kaggle 密钥值替换为 `***`（纯函数，可单测）。
- `persist_round(...)`：每轮落盘 `logs/<scenario_id>/round_<t>.json`。
"""
from __future__ import annotations

import os
import json
from datetime import datetime, timezone
from pathlib import Path

from config import settings
from src.acrm.types import to_dict


def _secrets() -> list:
    """收集需要脱敏的密钥值（只返回非空值，避免空串全局替换）。"""
    keys = [
        getattr(settings, "LLM_API_KEY", ""),
        getattr(settings, "LLM_DS_API_KEY", ""),
        os.getenv("KAGGLE_KEY", ""),
    ]
    return [k for k in keys if k]


def redact(text):
    """把密钥值替换为 `***`。

    对 dict/list/tuple 递归脱敏（BUG-4）；对字符串替换 LLM/Kaggle 密钥；其余原样返回。
    """
    if text is None:
        return None
    if isinstance(text, dict):
        return {k: redact(v) for k, v in text.items()}
    if isinstance(text, (list, tuple)):
        return [redact(x) for x in text]
    if not isinstance(text, str):
        return text
    out = text
    for secret in _secrets():
        out = out.replace(secret, "***")
    return out


def _redact_deep(obj):
    """递归脱敏（针对 dict/list 结构）。现在直接复用 `redact`（单一真相源，BUG-4）。"""
    return redact(obj)


def persist_round(scenario_id, round_t, state, action, outcome,
                  llm_request=None, llm_response=None, violations=None,
                  model_switched=False, model_used=None, logs_dir=None, extra=None) -> Path:
    """每轮审计落盘（唯一入口），返回写入的路径。"""
    logs_dir = Path(logs_dir) if logs_dir else Path(settings.LOGS_DIR)
    sid_dir = logs_dir / str(scenario_id)
    sid_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "scenario_id": str(scenario_id),
        "round": int(round_t),
        "ts": datetime.now(timezone.utc).isoformat(),
        "state": _redact_deep(to_dict(state)),
        "action": _redact_deep(to_dict(action)),
        "outcome": _redact_deep(to_dict(outcome)),
        "llm_request": _redact_deep(llm_request),
        "llm_response": _redact_deep(llm_response),
        "violations": _redact_deep([to_dict(v) for v in (violations or [])]),
        "model_switched": bool(model_switched),
        "model_used": model_used,
    }
    if extra:
        record["extra"] = _redact_deep(extra)

    path = sid_dir / f"round_{int(round_t)}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2, default=str)
    return path