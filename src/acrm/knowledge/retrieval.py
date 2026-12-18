"""Retrieval Stream（FR-9，ADR-6 no-embedding-API surrogate）。

s₀ 用 `memory.index.build_default_embedder()`（StructuredEmbedder）编码为确定性结构化向量，
在 `MemoryIndex` 里做余弦 top-k 检索，命中轨迹 `serialize_trajectory` 成 few-shot 文本；
相似度低于 `RETRIEVAL_SIM_FLOOR` 的标注「弱匹配」；冷启动（空索引）返回空列表并降级。
"""
from __future__ import annotations

from config import settings
from src.acrm.types import State, Trajectory
from src.acrm.memory.index import MemoryIndex, build_default_embedder
from src.acrm.memory.trajectory import serialize_trajectory


def s0_from_trajectory(traj: Trajectory) -> State:
    """从历史轨迹还原其触发态 s0（用于向量编码，与检索时当前 s0 同构）。"""
    tr = traj.trigger
    first = traj.steps[0].state if traj.steps else None
    return State(
        scenario_id=traj.scenario_id,
        round=0,
        ks_train=tr.ks_base,
        ks_oot=tr.ks_trigger,
        psi_oot=tr.psi_trigger,
        gap=abs(tr.ks_base - tr.ks_trigger),
        unstable_features=(first.unstable_features if first else []) or [],
        flags={"ks_delta": tr.delta},
    )


class RetrievalStream:
    """检索流：编码 s0 → top-k 历史轨迹 → few-shot 文本（含弱匹配标记）。"""

    def __init__(self, index: MemoryIndex = None, embedder=None,
                 sim_floor: float = None):
        self.index = index if index is not None else MemoryIndex()
        self.embedder = embedder or build_default_embedder()
        self.sim_floor = sim_floor if sim_floor is not None else settings.RETRIEVAL_SIM_FLOOR
        # traj_id -> Trajectory（或 JSON 路径，懒加载）
        self._store: dict = {}

    def __len__(self) -> int:
        return len(self.index)

    def add_trajectory(self, traj: Trajectory, traj_id: str = None) -> None:
        """把一条历史轨迹按 s0 编码写入索引（供后续检索复用）。"""
        traj_id = traj_id or traj.scenario_id
        vec = self.embedder.encode(s0_from_trajectory(traj))
        meta = {"traj_id": traj_id, "scenario_id": traj.scenario_id,
                "date": traj.trigger.date}
        self.index.add(vec, meta)
        self._store[traj_id] = traj

    def _load(self, traj_id: str) -> Trajectory:
        obj = self._store.get(traj_id)
        if obj is None:
            return None
        if isinstance(obj, Trajectory):
            return obj
        from src.acrm.memory.trajectory import load_trajectory
        return load_trajectory(obj)

    def retrieve(self, state: State, k: int = None) -> list:
        """检索 top-k 历史轨迹，返回 [{"traj_id", "similarity", "weak", "text"}, ...]。

        冷启动（空索引）返回空列表（降级：仅靠规则 + 偏好引导继续）。
        """
        k = k if k is not None else settings.RETRIEVAL_TOP_K
        if len(self.index) == 0:
            return []

        query = self.embedder.encode(state)
        hits = self.index.search(query, k=k)
        results = []
        for hit in hits:
            traj_id, sim = hit[0], hit[1]
            traj = self._load(traj_id)
            if traj is None:
                continue
            weak = sim < self.sim_floor
            text = serialize_trajectory(traj)
            if weak:
                text = f"[WEAK_MATCH similarity={sim:.3f}<{self.sim_floor}]\n" + text
            results.append({
                "traj_id": traj_id,
                "similarity": sim,
                "weak": weak,
                "text": text,
            })
        return results

    def retrieve_texts(self, state: State, k: int = None) -> list:
        """便捷方法：返回 few-shot 文本字符串列表（含弱匹配标记）。"""
        return [r["text"] for r in self.retrieve(state, k=k)]