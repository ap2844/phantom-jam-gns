"""Stage 2 data helpers: predecessor-aware acc rows and segments carrying recorded `a` and prehistory.

Segment layout (float array): (5, prehist + horizon + 1, n) with rows x, v, x_lead, v_lead, a.
The first `prehist` samples are RECORDED past samples preceding the rollout start sample (index `prehist`).
For models without memory prehist == 0 and the segments (first 4 rows) are identical to Stage 1's, drawn in
the same RNG order, so the Stage-2 `mlp` path reproduces Stage 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage1 import data as D1

DT = D1.DT
SEG_COLUMNS = ["x", "v", "x_lead", "v_lead", "a", "t"]


def run_lengths(frame: pd.DataFrame, dt: float = DT, tol: float = 1e-3) -> np.ndarray:
    """run[i] = number of consecutive predecessors of row i in the same (run_id, chunk_id) on the dt grid.

    Requires rows of a chunk to be contiguous in `frame` (verified); a row whose previous row is in another
    chunk or off-grid has run 0 (no valid predecessor).
    """
    codes = pd.factorize(frame["run_id"].astype(str).to_numpy() + "|" + frame["chunk_id"].astype(str).to_numpy())[0]
    if (np.diff(codes) != 0).sum() + 1 != codes.max() + 1:
        raise ValueError("chunk rows are not contiguous in the frame")
    t = frame["t"].to_numpy(float)
    n = len(t)
    ok = np.zeros(n, bool)
    ok[1:] = (codes[1:] == codes[:-1]) & (np.abs(np.diff(t) - dt) < tol)
    idx = np.arange(n)
    last_break = np.maximum.accumulate(np.where(~ok, idx, 0))
    return (idx - last_break).astype(np.int64)


def make_chunks(frame: pd.DataFrame, seg_len: int, dt: float = DT) -> list:
    chunks = []
    for _, group in frame.groupby(["run_id", "chunk_id"], sort=False, observed=True):
        group = group.sort_values("t")
        if len(group) < seg_len:
            continue
        if not np.allclose(np.diff(group["t"].to_numpy(dtype=np.float32)), dt, atol=0.02):
            continue
        chunks.append(group[SEG_COLUMNS].to_numpy(dtype=np.float32))
    return chunks


def sample_segments(chunks: list, count: int, rng: np.random.Generator, seg_len: int, dtype=np.float32) -> np.ndarray:
    """Same RNG call order as stage1.data.sample_segments; rows x, v, x_lead, v_lead, a."""
    if not chunks:
        raise ValueError("No valid rollout chunks")
    out = np.empty((5, seg_len, count), dtype=dtype)
    for i in range(count):
        chunk = chunks[rng.integers(0, len(chunks))]
        start = rng.integers(0, len(chunk) - (seg_len - 1))
        out[:, :, i] = chunk[start:start + seg_len, :5].T
    return out


def gather_windows(X: np.ndarray, idx: np.ndarray, L: int) -> np.ndarray:
    """(n, L, 3): rows idx-L+1 .. idx (oldest first, current sample last). Caller guarantees validity."""
    widx = idx[:, None] - np.arange(L - 1, -1, -1)[None, :]
    return X[widx]


class Prepared:
    """Per-controller arrays in training dtype plus predecessor info (cached chunks / validation segments)."""

    def __init__(self, arr: D1.ControllerArrays, dtype=np.float32):
        self.arr, self.dtype = arr, np.dtype(dtype)
        self.X = {"train": arr.Xtr.astype(dtype, copy=False), "val": arr.Xv.astype(dtype, copy=False)}
        self.y = {"train": arr.ytr.astype(dtype, copy=False), "val": arr.yv.astype(dtype, copy=False)}
        self.aprev = {}
        for s in ("train", "val"):
            y = self.y[s]
            ap = np.zeros_like(y)
            ap[1:] = y[:-1]
            self.aprev[s] = ap
        self.run = {"train": run_lengths(arr.train_frame), "val": run_lengths(arr.val_frame)}
        self._cache = {}

    def valid_idx(self, split: str, min_run: int) -> np.ndarray:
        key = ("valid", split, min_run)
        if key not in self._cache:
            self._cache[key] = np.flatnonzero(self.run[split] >= min_run)
        return self._cache[key]

    def chunks(self, seg_len: int) -> list:
        key = ("tr", seg_len)
        if key not in self._cache:
            self._cache[key] = make_chunks(self.arr.train_frame, seg_len)
        return self._cache[key]

    def val_segments(self, seg_len: int, count: int = 256) -> np.ndarray:
        key = ("va", seg_len, count)
        if key not in self._cache:
            ch = make_chunks(self.arr.val_frame, seg_len)
            segs = D1.fixed_segments(ch, seg_len, count)               # (m, seg_len, 6)
            self._cache[key] = np.ascontiguousarray(np.transpose(segs[:, :, :5], (2, 1, 0)), dtype=self.dtype)
        return self._cache[key]
