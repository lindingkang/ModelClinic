"""Specialist 统一接口契约（FR-6b，TRD §4.6）。

每个专家只做事、只返回 `Outcome`，不自行调用其它专家；彼此绝不直连，只与
Orchestrator 通信。`execute(context: dict) -> Outcome`。
"""
from __future__ import annotations

import abc

from src.acrm.types import Outcome


class Specialist(abc.ABC):
    """六专家统一基类。"""

    def __init__(self, client=None):
        self.client = client

    def _llm(self):
        """惰性获取 LLM 客户端（避免 import 循环与无 key 环境下的副作用）。"""
        if self.client is None:
            from src.acrm.llm.client import LlmClient
            self.client = LlmClient()
        return self.client

    @abc.abstractmethod
    def execute(self, context: dict) -> Outcome:
        raise NotImplementedError