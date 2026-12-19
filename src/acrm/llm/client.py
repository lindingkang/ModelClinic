"""LLM 接入（OpenAI 兼容，requests 直连，TRD §4.9）。

- `chat(messages, ...)`：调 `{LLM_BASE_URL}/chat/completions`，只取最终 `content`（丢弃
  `reasoning_content`），并做 JSON 容错提取。
- 超时 / 429 / 5xx 重试（`LLM_RETRY` 次，指数退避）。
- 主模型额度类错误（401/402）自动切备选 DeepSeek（`LLM_DS_*`）并记录 `model_switched`。
- `embed` 默认抛 NotImplementedError（ADR-6：网关 embeddings 不可用，no-embedding-API surrogate）。
"""
from __future__ import annotations

import json
import re
import time

import requests

from config import settings


class _QuotaError(Exception):
    """主模型额度不足（401/402），触发切备选。"""


class _RetryableError(Exception):
    """可重试的错误（超时 / 429 / 5xx）。"""


class _EmptyContentError(RuntimeError):
    """模型返回空 content（推理模型 token 预算被 reasoning 吃光的典型症状）。"""


def extract_json(text: str):
    """从 LLM 输出文本中宽容提取 JSON（dict）。

    1. 优先 ```json ... ``` 代码块；
    2. 否则取首个 `{` 到与之平衡的 `}`；
    3. 解析失败返回 None。
    """
    if not text:
        return None

    # 1) 代码块
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        block = m.group(1).strip()
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            block = _extract_balanced(block)
            if block:
                try:
                    return json.loads(block)
                except json.JSONDecodeError:
                    return None

    # 2) 首个平衡花括号
    obj = _extract_balanced(text)
    if obj is None:
        return None
    try:
        return json.loads(obj)
    except json.JSONDecodeError:
        return None


def _extract_balanced(text: str):
    """返回从首个 '{' 开始的平衡花括号子串，找不到返回 None。"""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == "\\" and in_str:
            escape = True
            continue
        if c == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


class LlmClient:
    """OpenAI 兼容 LLM 客户端（requests 直连，无需 openai 包）。"""

    def __init__(self, base_url=None, api_key=None, model=None,
                 ds_base_url=None, ds_api_key=None, ds_model=None):
        self.base_url = (base_url or settings.LLM_BASE_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.LLM_API_KEY
        self.model = model or settings.LLM_MODEL

        self.ds_base_url = (ds_base_url or settings.LLM_DS_BASE_URL).rstrip("/")
        self.ds_api_key = ds_api_key if ds_api_key is not None else settings.LLM_DS_API_KEY
        self.ds_model = ds_model or settings.LLM_DS_MODEL

        self.max_tokens = settings.LLM_MAX_TOKENS
        self.temperature = settings.LLM_TEMPERATURE
        self.timeout = settings.LLM_TIMEOUT
        self.retry = settings.LLM_RETRY

        # 每次调用的审计痕迹
        self.model_switched = False
        self.model_used = self.model
        self.last_record = {}

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------
    def chat(self, messages, model=None, max_tokens=None, temperature=0.0) -> str:
        """调用 LLM，返回最终 content 字符串（丢弃 reasoning_content）。"""
        return self.chat_record(messages, model=model, max_tokens=max_tokens,
                                temperature=temperature)["content"]

    def chat_record(self, messages, model=None, max_tokens=None, temperature=0.0) -> dict:
        """调用 LLM，返回结构化审计记录。

        返回字段：
            content          最终回答文本
            raw_response     完整 message 字典（含 reasoning_content 留痕）
            model            实际使用的模型
            model_switched   是否发生备用模型切换
        """
        self.model_switched = False
        done = False
        last_exc = None
        raw = None

        # 先主模型（GLM）；只有显式开启 LLM_ALLOW_FALLBACK 时才在额度错误后切备选（DeepSeek）。
        candidates = [(self.base_url, self.api_key, self.model)]
        if (getattr(settings, "LLM_ALLOW_FALLBACK", False)
                and self.ds_model and self.ds_model != self.model
                and self.ds_api_key):
            candidates.append((self.ds_base_url, self.ds_api_key, self.ds_model))

        for (base, key, mdl) in candidates:
            if done:
                break
            for attempt in range(1, self.retry + 1):
                try:
                    raw = self._post(base, key, mdl, messages, max_tokens, temperature)
                    data = raw.json() if hasattr(raw, "json") else raw
                    if not isinstance(data, dict):
                        raise _RetryableError("非 JSON 响应")
                    if "choices" not in data:
                        # 可能是错误结构
                        self._raise_api_error(data)
                    content = self._parse_content(data)
                    if not str(content).strip():
                        # 推理模型常见：reasoning 占满 token，正文为空。快速失败，
                        # 由上层（如 FeatureSelect）走确定性兜底，避免静默空转。
                        raise _EmptyContentError(
                            f"{mdl} 返回空 content（reasoning 可能耗尽 LLM_MAX_TOKENS="
                            f"{self.max_tokens}）")
                    self.model_used = mdl
                    self.model_switched = (mdl != self.model)
                    self.last_record = {
                        "content": content,
                        "raw_response": data.get("choices", [{}])[0].get("message", {}),
                        "model": mdl,
                        "model_switched": self.model_switched,
                    }
                    return dict(self.last_record)
                except _QuotaError as e:
                    last_exc = e
                    self.model_switched = True
                    break  # 切备选模型
                except _RetryableError as e:
                    last_exc = e
                    if attempt < self.retry:
                        time.sleep(self._backoff(attempt))
                        continue
                    break
                except requests.exceptions.RequestException as e:
                    last_exc = e
                    if attempt < self.retry:
                        time.sleep(self._backoff(attempt))
                        continue
                    break
        raise RuntimeError(f"LLM 调用失败（终因）: {last_exc}")

    def embed(self, texts, model=None) -> list:
        """（ADR-6）API 嵌入端点不可用，默认抛 NotImplementedError。

        Retrieval 使用 `memory.index.StructuredEmbedder` 的确定性结构化向量替代。
        """
        raise NotImplementedError(
            "ADR-6：网关 embeddings 端点不可用，本项目默认禁用 API 嵌入；"
            "请使用 memory.index.StructuredEmbedder（no-embedding-API surrogate）。"
        )

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _post(self, base, key, mdl, messages, max_tokens, temperature):
        url = f"{base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": mdl,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)

        if resp.status_code in (401, 402):
            raise _QuotaError(f"{mdl} 额度不足/未授权（HTTP {resp.status_code}）")
        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            raise _RetryableError(f"{mdl} 返回 HTTP {resp.status_code}")
        if resp.status_code != 200:
            raise _RetryableError(f"{mdl} 返回 HTTP {resp.status_code}: {resp.text[:300]}")
        return resp

    def _raise_api_error(self, data):
        err = data.get("error") or {}
        code = err.get("code")
        if code in ("insufficient_balance", "insufficient_quota"):
            raise _QuotaError(str(err.get("message", code)))
        raise _RetryableError(str(err.get("message", "未知 API 错误")))

    @staticmethod
    def _parse_content(data) -> str:
        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        # 丢弃 reasoning_content，只取最终 content（GLM-5.3-Flash）
        return msg.get("content") or ""

    @staticmethod
    def _backoff(attempt: int) -> float:
        return min(2.0 ** (attempt - 1), 8.0)