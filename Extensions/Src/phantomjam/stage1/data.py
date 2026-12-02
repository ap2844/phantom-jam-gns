"""Training data for Stage 1: Subhi's split/normalisation (stage0.subhi_data) as plain numpy arrays,
plus rollout chunk / segment helpers generalised to any horizon (default 80 transitions = 81 samples).

Segment layout used by the losses: float array (4, H+1, n) with rows x, v, x_lead, v_lead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0 import s1_data, subhi_data as sd
from phantomjam.stage0.common import sha256

DT = sd.DT
INPUT_COLUMNS = sd.INPUT_COLUMNS
ROLLOUT_COLUMNS = sd.ROLLOUT_COLUMNS


@dataclass
class ControllerArrays:
    name: str
    mean: np.ndarray
    std: np.ndarray
    Xtr: np.ndarray
    ytr: np.ndarray
    Xv: np.ndarray
    yv: np.ndarray
    train_frame: pd.DataFrame
    val_frame: pd.DataFrame
    _chunks: dict = None

    def train_chunks(self, seg_len: int) -> list:
        self._chunks = self._chunks or {}
        key = ("tr", seg_len)
        if key not in self._chunks:
            self._chunks[key] = make_chunks(self.train_frame, seg_len)
        return self._chunks[key]

    def val_segments(self, seg_len: int, count: int = 256) -> np.ndarray:
        self._chunks = self._chunks or {}
        key = ("va", seg_len, count)
        if key not in self._chunks:
            ch = make_chunks(self.val_frame, seg_len)
            self._chunks[key] = to_layout(fixed_segments(ch, seg_len, count))
        return self._chunks[key]


def load_arrays(pairs: pd.DataFrame | None = None, controllers=sd.CONTROLLER_TYPES) -> dict:
    if pairs is None:
        pairs = pd.read_parquet(s1_data.PAIRS)
    ds = sd.build_datasets(pairs)
    out = {}
    for c in controllers:
        d = ds[c]
        out[c] = ControllerArrays(
            name=c, mean=d.input_mean, std=d.input_std,
            Xtr=d.train[INPUT_COLUMNS].to_numpy(dtype=np.float32), ytr=d.train["a"].to_numpy(dtype=np.float32),
            Xv=d.validation[INPUT_COLUMNS].to_numpy(dtype=np.float32), yv=d.validation["a"].to_numpy(dtype=np.float32),
            train_frame=d.train, val_frame=d.validation)
    return out


def pairs_sha256() -> str:
    return sha256(s1_data.PAIRS)


# ------------------------------------------------------------------ chunks / segments
def make_chunks(frame: pd.DataFrame, seg_len: int = 81, dt: float = DT) -> list:
    """Subhi make_rollout_chunks with a configurable minimum length (same group order)."""
    chunks = []
    for _, group in frame.groupby(["run_id", "chunk_id"], sort=False, observed=True):
        group = group.sort_values("t")
        if len(group) < seg_len:
            continue
        times = group["t"].to_numpy(dtype=np.float32)
        if not np.allclose(np.diff(times), dt, atol=0.02):
            continue
        chunks.append(group[ROLLOUT_COLUMNS].to_numpy(dtype=np.float32))
    return chunks


def fixed_segments(chunks: list, seg_len: int = 81, count: int = 256) -> np.ndarray:
    """Subhi fixed_validation_segments with configurable segment length -> (m, seg_len, 5)."""
    cand = []
    for chunk in chunks:
        last_start = len(chunk) - seg_len
        if last_start < 0:
            continue
        for start in np.linspace(0, last_start, num=min(4, last_start + 1), dtype=int):
            cand.append(chunk[start:start + seg_len])
    if not cand:
        raise ValueError("No valid rollout segments in validation data")
    if len(cand) > count:
        idx = np.linspace(0, len(cand) - 1, count, dtype=int)
        cand = [cand[i] for i in idx]
    return np.stack(cand)


def sample_segments(chunks: list, count: int, rng: np.random.Generator, seg_len: int = 81,
                    dtype=np.float32) -> np.ndarray:
    """Subhi sample_rollout_segments (same rng call order) written directly in (4, seg_len, count) layout."""
    if not chunks:
        raise ValueError("No valid rollout chunks")
    out = np.empty((4, seg_len, count), dtype=dtype)
    for i in range(count):
        chunk = chunks[rng.integers(0, len(chunks))]
        start = rng.integers(0, len(chunk) - (seg_len - 1))
        out[:, :, i] = chunk[start:start + seg_len, :4].T
    return out


def to_layout(segs: np.ndarray, dtype=np.float32) -> np.ndarray:
    """(m, L, 5) -> (4, L, m) contiguous."""
    return np.ascontiguousarray(np.transpose(segs[:, :, :4], (2, 1, 0)), dtype=dtype)
