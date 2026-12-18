"""Retrieval Stream（FR-9，ADR-6，HR-4 / HR-6）。

s₀ 用 `memory.index.build_default_embedder()`（MultiViewEmbedder）编码为**多视图**向量，
在 `MemoryIndex` 里做晚期融合 top-k 检索，命中轨迹 `serialize_trajectory` 成 few-shot 文本；
相似度低于 `RETRIEVAL_SIM_FLOOR` 的标注「弱匹配」；冷启动（空索引）返回空列表并降级。

HR-4：新增「暖机」——run 前从 `logs/<sid>/trajectory_*.json` 灌入历史轨迹，
修复「索引空 + 跑完才写」导致的检索永不生效。`MemoryManager` 是长期 SAO 的唯一写/存/召回入口。
"""
from __future__ import annotations

from pathlib import Path

from config import settings
from src.acrm.types import State, Trajectory
from src.acrm.memory.index import MemoryIndex, build_default_embedder
from src.acrm.memory.trajectory import serialize_trajectory, load_trajectory


def s0_from_trajectory(traj: Trajectory) -> State:
    """从历史轨迹还原其触发态 s0（与检索时当前 s0 同构，多视图编码用）。"""
    tr = traj.trigger
    first = traj.steps[0].state if traj.steps else None
    flags = {"ks_delta": tr.delta, "ks_base": tr.ks_base}
    if first is not None:
        # 携带首步的逐特征 PSI/IV 与好坏样本量，供特征/客群视图编码
        for key in ("psi_features", "iv_features", "good", "bad", "bad_rate",
                    "relative_decay"):
            if key in (first.flags or {}):
                flags[key] = first.flags[key]
    return State(
        scenario_id=traj.scenario_id,
        round=0,
        ks_train=tr.ks_base,
        ks_oot=tr.ks_trigger,
        psi_oot=tr.psi_trigger,
        gap=abs(tr.ks_base - tr.ks_trigger),
        unstable_features=(first.unstable_features if first else []) or [],
        cohort_size=(first.cohort_size if first else 0),
        feature_count=(first.feature_count if first else 0),
        obs_window=(first.obs_window if first else 0),
        flags=flags,
    )


class RetrievalStream:
    """检索流：多视图编码 s0 → 晚期融合 top-k 历史轨迹 → few-shot 文本。"""

    def __init__(self, index: MemoryIndex = None, embedder=None,
                 sim_floor: float = None):
        self.index = index if index is not None else MemoryIndex()
        self.embedder = embedder or build_default_embedder()
        self.sim_floor = sim_floor if sim_floor is not None else settings.RETRIEVAL_SIM_FLOOR
        self._store: dict = {}   # traj_id -> Trajectory

    def __len__(self) -> int:
        return len(self.index)

    def add_trajectory(self, traj: Trajectory, traj_id: str = None) -> None:
        """把一条历史轨迹按 s0 编码写入索引（供后续检索复用）。"""
        traj_id = traj_id or traj.scenario_id
        views = self.embedder.encode(s0_from_trajectory(traj))
        meta = {"traj_id": traj_id, "scenario_id": traj.scenario_id,
                "date": traj.trigger.date, "result": traj.result.value}
        self.index.add(views, meta)
        self._store[traj_id] = traj

    def has(self, traj_id: str) -> bool:
        return traj_id in self._store

    def warmup_from_logs(self, logs_dir=None, scenario_id: str = None,
                         limit: int = 50) -> int:
        """HR-4：从历史 `trajectory_*.json` 暖机索引。返回新灌入条数。"""
        logs_dir = Path(logs_dir) if logs_dir else Path(settings.LOGS_DIR)
        if not logs_dir.exists():
            return 0
        sid_dirs = ([logs_dir / scenario_id] if scenario_id
                    else [p for p in logs_dir.iterdir() if p.is_dir()])
        added = 0
        for sd in sid_dirs:
            if not sd.exists():
                continue
            files = sorted(sd.glob("trajectory_*.json"))
            for fp in files[-limit:]:
                key = f"{sd.name}:{fp.name}"
                if self.has(key):
                    continue
                try:
                    traj = load_trajectory(fp)
                except Exception:
                    continue
                if not traj.steps:
                    continue
                self.add_trajectory(traj, traj_id=key)
                added += 1
        return added

    def _load(self, traj_id: str) -> Trajectory:
        return self._store.get(traj_id)

    def retrieve(self, state: State, k: int = None) -> list:
        """检索 top-k 历史轨迹，返回 [{"traj_id","similarity","weak","text"}, ...]。"""
        k = k if k is not None else settings.RETRIEVAL_TOP_K
        if len(self.index) == 0:
            return []

        query = self.embedder.encode(state)
        hits = self.index.search(query, k=k, weights=settings.RETRIEVAL_VIEW_WEIGHTS)
        results = []
        for hit in hits:
            traj_id, sim, _meta = hit[0], hit[1], hit[2]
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

    def save(self, path=None) -> None:
        path = Path(path) if path else Path(settings.MEMORY_INDEX_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.index.save(path)

    def load(self, path=None) -> None:
        path = Path(path) if path else Path(settings.MEMORY_INDEX_PATH)
        if not path.exists():
            return
        try:
            self.index.load(path)
        except Exception:
            pass


class MemoryManager:
    """长期 SAO 记忆的唯一写/存/召回入口（HR-4 分层：Recorder 只管审计）。

    - `remember(traj)`：会话结束把长期 SAO 写入检索记忆。
    - `recall(state)`：召回 top-k few-shot 供 Orchestrator。
    - `warmup(...)` / `save()` / `load()`：冷启动暖机与持久化。
    """

    def __init__(self, stream: RetrievalStream = None):
        self.stream = stream or RetrievalStream()

    def __len__(self) -> int:
        return len(self.stream)

    def warmup(self, logs_dir=None, scenario_id=None) -> int:
        return self.stream.warmup_from_logs(logs_dir, scenario_id)

    def remember(self, traj: Trajectory, traj_id: str = None) -> None:
        try:
            self.stream.add_trajectory(traj, traj_id=traj_id)
        except Exception:
            pass

    def recall(self, state: State, k: int = None) -> list:
        return self.stream.retrieve(state, k=k)

    def recall_texts(self, state: State, k: int = None) -> list:
        return self.stream.retrieve_texts(state, k=k)

    def save(self) -> None:
        self.stream.save()

    def load(self) -> None:
        self.stream.load()
