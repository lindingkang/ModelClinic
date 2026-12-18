"""本地 numpy 余弦向量索引 + 嵌入（FR-9，ADR-6）。

ADR-6：Retrieval 的 s₀ 编码用**确定性结构化向量**（StructuredEmbedder），
不调 API 嵌入端（网关 embeddings 不可用）。保留 Embedder 抽象接口 +
ApiEmbedder 实现，默认不启用 —— no-embedding-API surrogate。

s₀ 向量 = 拼接 [KS_delta 归一化, PSI 归一化, 场景类型 one-hot,
受影响特征类别 one-hot]，L2 归一化后做余弦相似。
"""
from __future__ import annotations

import abc

import numpy as np

from src.acrm.types import State


# ---------------------------------------------------------------------------
# 嵌入器
# ---------------------------------------------------------------------------
class Embedder(abc.ABC):
    """嵌入抽象接口（FR-9）。默认实现为确定性结构化向量。"""

    @abc.abstractmethod
    def encode(self, state: State) -> np.ndarray:
        raise NotImplementedError


class StructuredEmbedder(Embedder):
    """确定性结构化向量（no-embedding-API surrogate，ADR-6）。零成本、可单测。"""

    SCENARIO_TYPES = ["behavioral", "mild_stable", "structural"]
    # 受影响特征类别词表（用于 unstable_features -> 类别 one-hot）
    _CATEGORY_KEYWORDS = [
        ("fico", "fico"), ("dti/inc/income", "income"),
        ("delinq/dpd/late", "delinquency"), ("amnt/loan/installment/bal", "debt"),
        ("acc/revol/util/il/bc", "credit_history"),
    ]
    CATEGORIES = ["fico", "income", "delinquency", "debt", "credit_history", "other"]

    def _scenario_type(self, state: State) -> str:
        sid = (state.scenario_id or "").lower()
        if "behavioral" in sid:
            return "behavioral"
        if "mild" in sid or "stable" in sid:
            return "mild_stable"
        if "structural" in sid:
            return "structural"
        return "mild_stable"

    def _category_features(self, state: State) -> np.ndarray:
        vec = np.zeros(len(self.CATEGORIES), dtype=np.float64)
        feats = state.unstable_features or []
        if not feats:
            vec[self.CATEGORIES.index("other")] = 1.0
            return vec
        for f in feats:
            name = (f.get("name", "") if isinstance(f, dict) else str(f)).lower()
            assigned = False
            for kw, cat in self._CATEGORY_KEYWORDS:
                if any(k in name for k in kw.split("/")):
                    vec[self.CATEGORIES.index(cat)] += 1.0
                    assigned = True
                    break
            if not assigned:
                vec[self.CATEGORIES.index("other")] += 1.0
        s = vec.sum()
        return vec / s if s > 0 else vec

    def encode(self, state: State) -> np.ndarray:
        ks_delta = float(state.flags.get("ks_delta", state.ks_train - state.ks_oot) or 0.0)
        ks_norm = float(np.clip(abs(ks_delta) / 0.06, 0.0, 1.0))
        psi_norm = float(np.clip((state.psi_oot or 0.0) / 0.20, 0.0, 1.0))

        scenario = self._scenario_type(state)
        scen_vec = np.zeros(len(self.SCENARIO_TYPES), dtype=np.float64)
        if scenario in self.SCENARIO_TYPES:
            scen_vec[self.SCENARIO_TYPES.index(scenario)] = 1.0

        cat_vec = self._category_features(state)

        vec = np.concatenate([np.array([ks_norm, psi_norm]), scen_vec, cat_vec])
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


class ApiEmbedder(Embedder):
    """API 嵌入（Qwen3-Embedding-8B）—— 默认不启用，余额恢复可切换。"""

    def __init__(self, client=None):
        self._client = client

    def encode(self, state: State) -> np.ndarray:
        if self._client is None:
            from src.acrm.llm.client import LlmClient
            self._client = LlmClient()
        text = (
            f"scenario={state.scenario_id} ks_delta={state.flags.get('ks_delta', 0)} "
            f"psi={state.psi_oot} unstable={[f.get('name') for f in (state.unstable_features or [])]}"
        )
        vecs = self._client.embed([text])
        v = np.asarray(vecs[0], dtype=np.float64)
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v


# ---------------------------------------------------------------------------
# 内存索引（numpy 余弦相似）
# ---------------------------------------------------------------------------
class MemoryIndex:
    """本地 numpy 余弦相似向量索引（无需 chromadb，可审计、可持久化）。"""

    def __init__(self):
        self.vectors: np.ndarray | None = None
        self.meta: list = []

    def __len__(self) -> int:
        return 0 if self.vectors is None else self.vectors.shape[0]

    def add(self, vector: np.ndarray, meta: dict | None = None) -> None:
        v = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        if self.vectors is None:
            self.vectors = v
        else:
            self.vectors = np.vstack([self.vectors, v])
        self.meta.append(meta or {})

    def search(self, query: np.ndarray, k: int = 3) -> list:
        """余弦相似 top-k 检索，返回 [(traj_id, sim), ...]。冷启动返回空列表。"""
        if self.vectors is None or self.vectors.shape[0] == 0:
            return []
        q = np.asarray(query, dtype=np.float32)
        qn = q / (np.linalg.norm(q) + 1e-12)
        vn = self.vectors / (np.linalg.norm(self.vectors, axis=1, keepdims=True) + 1e-12)
        sims = vn @ qn
        order = np.argsort(-sims)[:k]
        out = []
        for i in order:
            sim = float(sims[i])
            meta = self.meta[int(i)]
            traj_id = meta.get("traj_id", str(int(i)))
            out.append((traj_id, sim, meta))
        return out

    def save(self, path) -> None:
        np.savez(path, vectors=self.vectors,
                 meta=np.array(self.meta, dtype=object))

    def load(self, path) -> None:
        data = np.load(path, allow_pickle=True)
        self.vectors = data["vectors"]
        self.meta = list(data["meta"])


def build_default_embedder() -> Embedder:
    """返回默认嵌入器：StructuredEmbedder（no-embedding-API surrogate）。"""
    return StructuredEmbedder()