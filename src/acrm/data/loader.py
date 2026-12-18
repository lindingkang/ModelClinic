"""数据加载（FR-17）—— 分块读取 + dtype 下转，内存友好。

- 读 `data/raw/accepted_2007_to_2018Q4.csv.gz`（151 列、约 2.26M 行）。
- 用 usecols 只读建模所需列（剔除泄露/无用列），按块（chunksize）读取，
  每块立即把 float64->float32、int64->int32，并完成目标映射 + 剔除未成熟样本，
  从而把内存峰值从「全量一次 materialize（约 7GB，会 OOM）」压到 ~1GB。

历史教训：全量 `pd.read_csv(low_memory=False)` + 事后下转会产生 float64 中间态 +
对象列字符串膨胀，峰值 >7GB，被内核 OOM-killer 杀掉。故必须分块 + 提前下转。
"""
from __future__ import annotations

import gzip

import numpy as np
import pandas as pd

from config import settings
from .leakage import is_leakage, is_useless
from .target import map_target_series


# 需要保留为 object/category 的非数值列（用于分箱/编码）
_CATEGORICAL_LIKE = {
    "term", "grade", "sub_grade", "emp_length", "home_ownership",
    "verification_status", "purpose", "addr_state", "initial_list_status",
    "application_type", "verification_status_joint", "earliest_cr_line",
    "issue_d", "loan_status",
}

_DEFAULT_CHUNK = 300_000


def parse_issue_d(value) -> pd.Timestamp:
    """把 `Apr-2008` 这类月-年字符串解析成月初 datetime。"""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    s = str(value).strip()
    for fmt in ("%b-%Y", "%B-%Y", "%Y-%m-%d"):
        try:
            return pd.to_datetime(s, format=fmt)
        except ValueError:
            continue
    return pd.NaT


def _header_columns(path) -> list:
    """只读第一行拿到列名（gzip 流式，避免整文件解压）。"""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    return header.strip().split(",")


def load_modeling_frame(path=None, parse_dates: bool = True,
                        target_n: int | None = None,
                        date_range: tuple | None = None,
                        seed: int = 42, chunk_size: int = _DEFAULT_CHUNK) -> pd.DataFrame:
    """分块加载建模 DataFrame（已剔除泄露/无用列、映射目标、DROP 未成熟样本）。

    参数
    ----
    - target_n : 若给定，从 class=0/1 出清样本中「随机」抽取约 target_n 行并打乱返回
      （保持自然坏样本率，非「好/坏平衡」的分层抽，BUG-5 docstring 修正）；否则返回全部出清样本。
    - date_range : (start, end) 字符串，仅保留 issue_d ∈ [start, end] 的行（月-年/日期均可）。
    """
    path = str(path or settings.RAW_DATA_FILE)
    cols = _header_columns(path)
    keep = [c for c in cols if (not is_leakage(c)) and (not is_useless(c))]

    dtypes = {c: "object" for c in _CATEGORICAL_LIKE if c in keep}

    pieces = []
    good_buf, bad_buf = [], []

    reader = pd.read_csv(path, usecols=keep, dtype=dtypes,
                         chunksize=chunk_size, low_memory=False)

    for chunk in reader:
        # 数值列下转，减小内存（每块单独做，避免 float64 中间态累积）
        for c in chunk.columns:
            if c in dtypes:
                continue
            if chunk[c].dtype == "float64":
                chunk[c] = chunk[c].astype("float32")
            elif chunk[c].dtype == "int64":
                chunk[c] = chunk[c].astype("int32")

        if parse_dates and "issue_d" in chunk.columns:
            chunk["issue_d"] = chunk["issue_d"].map(parse_issue_d)

        # 日期范围过滤（在 parse 之后）
        if date_range is not None and "issue_d" in chunk.columns:
            s = pd.to_datetime(str(date_range[0]))
            e = pd.to_datetime(str(date_range[1]))
            mask = (chunk["issue_d"] >= s) & (chunk["issue_d"] <= e) | chunk["issue_d"].isna()
            chunk = chunk[mask]

        # 目标映射（ADR-2）：DROP 未成熟 -> y=NaN
        y, _ = map_target_series(chunk["loan_status"])
        chunk = chunk.drop(columns=["loan_status"])
        chunk["y"] = y.astype("float32")
        chunk = chunk[chunk["y"].notna()]

        if target_n:
            g = chunk[chunk["y"] == 0]
            b = chunk[chunk["y"] == 1]
            if len(g):
                good_buf.append(g)
            if len(b):
                bad_buf.append(b)
        else:
            pieces.append(chunk)

    if target_n:
        all_parts = good_buf + bad_buf
        if not all_parts:
            return pd.DataFrame(columns=keep + ["y"])
        frame = pd.concat(all_parts, ignore_index=True)
        if len(frame) > target_n:
            frame = frame.sample(n=target_n, random_state=seed)
        return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if not pieces:
        # 空结果（如 date_range 无命中）：返回空框架，列结构对齐
        return pd.DataFrame(columns=keep + ["y"])

    return pd.concat(pieces, ignore_index=True).reset_index(drop=True)


def load_full_raw(path=None, nrows=None) -> pd.DataFrame:
    """加载完整 151 列原始数据（探查用，非建模主路径）。"""
    path = path or settings.RAW_DATA_FILE
    return pd.read_csv(str(path), low_memory=False, nrows=nrows)


# 建模帧缓存路径（一次性加载后复用，避免每次 140s 重读 gz）
CACHE_PATH = settings.PROCESSED_DIR / "modeling_frame.parquet"


def get_modeling_frame(use_cache: bool = True, rebuild: bool = False,
                       verbose: bool = True) -> pd.DataFrame:
    """返回完整建模帧（已映射目标、剔除泄露/无用列、DROP 未成熟）。

    优先读缓存 parquet（秒级）；无缓存或 rebuild=True 时走分块加载并回写缓存。
    采样/日期过滤由调用方在内存中做（本函数返回完整帧）。
    """
    if use_cache and not rebuild and CACHE_PATH.exists():
        if verbose:
            print(f"[loader] 命中缓存 {CACHE_PATH.name}，读取中…", flush=True)
        return pd.read_parquet(CACHE_PATH)

    if verbose:
        print("[loader] 无缓存，分块全量加载（一次性约 2~3 分钟）…", flush=True)
    df = load_modeling_frame(parse_dates=True)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"[loader] 写缓存 {CACHE_PATH.name}（{len(df)} 行）…", flush=True)
    df.to_parquet(CACHE_PATH, index=False)
    return df