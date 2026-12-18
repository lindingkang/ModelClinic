"""本地 numpy 向量索引 + 多视图嵌入（FR-9，ADR-6，HR-6）。

ADR-6：Retrieval 的 s₀ 编码用**确定性结构化向量**，不调 API 嵌入端。
HR-6：由「11 维单向量」升级为**多视图 + 晚期融合**：

- `global`  全局状态短向量（KS/gap/PSI/AUC/衰减/样本量…，robust 归一 + clip）
- `feature` 特征级长向量（**特征名 hashing** 到固定维度，权重 = PSI(+IV)，
             catalog 变动不错位；不使用 scenario_id，避免标签泄漏）
- `segment` 客群/分段短向量（样本量 / 坏率等，可选）

检索相似度 = 各视图余弦的加权和（晚期融合，权重可调）：
    sim = w_g·cos_g + w_f·cos_f + w_s·cos_s

保留 `ApiEmbedder`（返回 `{\"dense\": vec}`）与单向量兼容入口。
"""
from __future__ import annotations

import abc
import hashlib

import numpy as np

from config import settings
from src.acrm.types import State


# ---------------------------------------------------------------------------
# 嵌入器
# ---------------------------------------------------------------------------
class Embedder(abc.ABC):
    """嵌入抽象接口：`encode(state) -> {view_name: np.ndarray}`。"""

    @abc.abstractmethod
    def encode(self, state: State) -> dict:
        raise NotImplementedError


def _clip01(x) -> float:
    try:
        return float(np.clip(float(x), 0.0, 1.0))
    except (TypeError, ValueError):
        return 0.0


def _norm_log(x, cap=1_000_000.0) -> float:
    try:
        return _clip01(np.log1p(max(float(x), 0.0)) / np.log1p(cap))
    except (TypeError, ValueError):
        return 0.0


def _stable_bucket(name: str, dim: int) -> int:
    """稳定哈希到 [0, dim)（用 md5，避免 Python hash 随机化）。"""
    h = hashlib.md5(str(name).encode("utf-8")).hexdigest()
    return int(h, 16) % dim


class MultiViewEmbedder(Embedder):
    """确定性多视图嵌入（no-embedding-API surrogate，HR-6）。零成本、可单测。"""

    GLOBAL_DIM = 14
    SEGMENT_DIM = 3

    def __init__(self, hash_dim: int = None):
        self.hash_dim = int(hash_dim or settings.RETRIEVAL_HASH_DIM)

    # ---- 视图 1：全局状态 ----
    def _global_view(self, state: State) -> np.ndarray:
        ks_train = _clip01(state.ks_train)
        ks_oot = _clip01(state.ks_oot)
        gap = _clip01((state.gap or 0.0) / 0.5)
        psi = _clip01((state.psi_oot or 0.0) / 0.20)
        auc = state.auc_oot if state.auc_oot is not None else 0.5
        auc_n = _clip01((float(auc) - 0.5) / 0.5)
        ks_delta = float(state.flags.get("ks_delta", (state.ks_train - state.ks_oot)) or 0.0)
        delta_n = _clip01(abs(ks_delta) / 0.20)
        ks_base = float(state.flags.get("ks_base", state.ks_train) or 0.0)
        decay = (ks_base - float(state.ks_oot)) / ks_base if ks_base > 1e-9 else 0.0
        decay_n = _clip01(abs(decay) / 0.5)
        vec = np.array([
            ks_train, ks_oot, gap, psi, auc_n, delta_n, decay_n,
            _norm_log(state.cohort_size), _clip01((state.obs_window or 0) / 1460.0),
            _clip01((state.feature_count or 0) / 400.0),
            _norm_log(state.flags.get("good", 0)), _norm_log(state.flags.get("bad", 0)),
            _clip01(float(state.flags.get("bad_rate", 0.0) or 0.0)),
            _clip01(float(state.flags.get("relative_decay", decay) or decay)),
        ], dtype=np.float64)
        return _l2(vec)

    # ---- 视图 2：特征级（hashing）----
    def _feature_view(self, state: State) -> np.ndarray:
        vec = np.zeros(self.hash_dim, dtype=np.float64)
        psi_map = state.flags.get("psi_features") or {}
        iv_map = state.flags.get("iv_features") or {}
        # 优先用逐特征 PSI；否则退回 unstable_features
        items = {}
        if isinstance(psi_map, dict) and psi_map:
            for k, v in psi_map.items():
                try:
                    items[str(k)] = float(v)
                except (TypeError, ValueError):
                    continue
        if not items:
            for f in (state.unstable_features or []):
                if isinstance(f, dict) and f.get("name") is not None:
                    try:
                        items[str(f["name"])] = float(f.get("psi", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        items[str(f["name"])] = 0.0
        for name, psi in items.items():
            idx = _stable_bucket(name, self.hash_dim)
            iv = 0.0
            if isinstance(iv_map, dict):
                try:
                    iv = float(iv_map.get(name, 0.0) or 0.0)
                except (TypeError, ValueError):
                    iv = 0.0
            weight = 0.7 * _clip01(psi / 0.20) + 0.3 * _clip01(iv / 0.5)
            # 身份项（无论 PSI 大小都记该特征出现过）+ 强度项
            vec[idx] += 1.0 + weight
        return _l2(vec)

    # ---- 视图 3：客群/分段 ----
    def _segment_view(self, state: State) -> np.ndarray:
        vec = np.array([
            _norm_log(state.cohort_size),
            _clip01(float(state.flags.get("bad_rate", 0.0) or 0.0)),
            _clip01((state.obs_window or 0) / 1460.0),
        ], dtype=np.float64)
        return _l2(vec)

    def encode(self, state: State) -> dict:
        return {
            "global": self._global_view(state),
            "feature": self._feature_view(state),
            "segment": self._segment_view(state),
        }


# 兼容旧名字（文档/外部引用）
StructuredEmbedder = MultiViewEmbedder


class ApiEmbedder(Embedder):
    """API 嵌入（默认不启用，余额恢复可切换）。返回单视图 `{\"dense\": vec}`。"""

    def __init__(self, client=None):
        self._client = client

    def encode(self, state: State) -> dict:
        if self._client is None:
            from src.acrm.llm.client import LlmClient
            self._client = LlmClient()
        text = (
            f"scenario={state.scenario_id} ks_delta={state.flags.get('ks_delta', 0)} "
            f"psi={state.psi_oot} unstable={[f.get('name') for f in (state.unstable_features or [])]}"
        )
        vecs = self._client.embed([text])
        return {"dense": _l2(np.asarray(vecs[0], dtype=np.float64))}


def _l2(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _as_views(obj) -> dict:
    """兼容：np.ndarray -> {\"dense\": v}；dict 原样。"""
    if isinstance(obj, dict):
        return {str(k): np.asarray(v, dtype=np.float64) for k, v in obj.items()}
    return {"dense": np.asarray(obj, dtype=np.float64)}


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


# ---------------------------------------------------------------------------
# 内存索引（多视图余弦 + 晚期融合）
# ---------------------------------------------------------------------------
_DEFAULT_WEIGHTS = {"global": 0.4, "feature": 0.4, "segment": 0.2}


class MemoryIndex:
    """多视图余弦索引（晚期融合；可持久化；可审计）。"""

    def __init__(self):
        # view_name -> np.ndarray shape (n, dim)
        self.views: dict = {}
        self.meta: list = []

    def __len__(self) -> int:
        if not self.views:
            return 0
        return int(next(iter(self.views.values())).shape[0])

    def add(self, views, meta: dict | None = None) -> None:
        views = _as_views(views)
        if not views:
            return
        # 视图集合或维度不一致（例如 hash_dim 变化）→ 整体重建，保证视图/条目严格对齐。
        if self.views and (
                set(views) != set(self.views)
                or any(self.views[n].shape[1] != np.asarray(views[n]).size
                       for n in views)):
            self.views, self.meta = {}, []
        for name, vec in views.items():
            row = np.asarray(vec, dtype=np.float32).reshape(1, -1)
            if name not in self.views:
                self.views[name] = row
            else:
                self.views[name] = np.vstack([self.views[name], row])
        self.meta.append(meta or {})

    def _weights(self, weights=None) -> dict:
        if isinstance(weights, dict):
            return {k: float(v) for k, v in weights.items()}
        if isinstance(weights, (list, tuple)):
            names = ["global", "feature", "segment"]
            return {n: float(w) for n, w in zip(names, weights)}
        return dict(_DEFAULT_WEIGHTS)

    def search(self, query, k: int = 3, weights=None) -> list:
        """多视图余弦晚期融合 top-k，返回 [(traj_id, sim, meta), ...]。冷启动返回空。"""
        if len(self) == 0:
            return []
        q = _as_views(query)
        w = self._weights(weights)
        sims = []
        for i in range(len(self)):
            total, wsum = 0.0, 0.0
            for name, qv in q.items():
                if name not in self.views:
                    continue
                wi = w.get(name, 0.0)
                if wi <= 0:
                    continue
                total += wi * _cos(qv, self.views[name][i])
                wsum += wi
            sims.append(total / wsum if wsum > 0 else 0.0)
        order = np.argsort(-np.asarray(sims))[:k]
        out = []
        for i in order:
            meta = self.meta[int(i)] if int(i) < len(self.meta) else {}
            traj_id = meta.get("traj_id", str(int(i)))
            out.append((traj_id, float(sims[int(i)]), meta))
        return out

    def save(self, path) -> None:
        arrays = {f"view__{name}": arr for name, arr in self.views.items()}
        arrays["meta"] = np.array(self.meta, dtype=object)
        np.savez(path, **arrays)

    def load(self, path) -> None:
        data = np.load(path, allow_pickle=True)
        self.views = {k[len("view__"):]: data[k] for k in data.files if k.startswith("view__")}
        self.meta = list(data["meta"]) if "meta" in data.files else []


def build_default_embedder() -> Embedder:
    """返回默认嵌入器：MultiViewEmbedder（no-embedding-API surrogate，HR-6）。"""
    return MultiViewEmbedder()
