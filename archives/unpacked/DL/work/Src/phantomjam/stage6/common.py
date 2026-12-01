"""Vehicle bookkeeping, per-(type, vehicle) data splits, the 12-slot replay system and the replay wrapper.

Class index c = type_index * 4 + vehicle_index (0..11), type order = stage0 TYPES, vehicle order = VEHICLES.
Nothing here modifies stage0: `replay_vehicle` calls stage0 `replay_events` with every event relabelled to the first
controller type (so stage0 passes c == 0 for every row) and a model shim that ignores that c and uses a per-row class
vector looked up from the events (same row order as stage0's batch: successfully extracted events in event order).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0.common import TYPES
from phantomjam.stage0.replay_np import event_series, replay_events
from phantomjam.stage1 import data as D

VEHICLES = ("Audi(A6)", "BMW(X5)", "Mercedes(AClass)", "Tesla(Model3)")
VEH_SHORT = {"Audi(A6)": "Audi", "BMW(X5)": "BMW", "Mercedes(AClass)": "Mercedes", "Tesla(Model3)": "Tesla"}
N_VEH = len(VEHICLES)
N_CLASSES = len(TYPES) * N_VEH


def class_index(controller: str, vehicle: str) -> int:
    return TYPES.index(str(controller)) * N_VEH + VEHICLES.index(str(vehicle))


def vehicle_ids(frame: pd.DataFrame) -> np.ndarray:
    """int64 vehicle index per row of a frame with `follower_vehicle` (raises on an unknown vehicle)."""
    s = frame["follower_vehicle"].astype(str)
    idx = s.map({v: i for i, v in enumerate(VEHICLES)})
    if idx.isna().any():
        raise ValueError(f"unknown follower_vehicle values: {sorted(set(s[idx.isna()]))}")
    return idx.to_numpy(np.int64)


# ------------------------------------------------------------------ per-(type, vehicle) data
def vehicle_arrays(arr: D.ControllerArrays, vehicle: str, norm: str = "vehicle") -> D.ControllerArrays:
    """Rows of `arr` (type-level train/val) belonging to one follower vehicle.

    norm = "vehicle": mean/std from this vehicle's train rows (V-roll);  "type": keep the type-level mean/std (V-ft)."""
    trf = arr.train_frame[arr.train_frame["follower_vehicle"].astype(str) == vehicle]
    vaf = arr.val_frame[arr.val_frame["follower_vehicle"].astype(str) == vehicle]
    if trf.empty or vaf.empty:
        raise ValueError(f"{arr.name}/{vehicle}: empty train ({len(trf)}) or validation ({len(vaf)}) rows")
    if norm == "vehicle":
        x = trf[D.INPUT_COLUMNS].to_numpy(np.float64)
        mean, std = x.mean(0), x.std(0)
        if not (np.all(np.isfinite(mean)) and np.all(std > 1e-8)):
            raise ValueError(f"bad input statistics for {arr.name}/{vehicle}")
        mean, std = mean.astype(np.float32), std.astype(np.float32)
    elif norm == "type":
        mean, std = arr.mean, arr.std
    else:
        raise ValueError(norm)
    return D.ControllerArrays(
        name=f"{arr.name}/{VEH_SHORT[vehicle]}", mean=mean, std=std,
        Xtr=trf[D.INPUT_COLUMNS].to_numpy(np.float32), ytr=trf["a"].to_numpy(np.float32),
        Xv=vaf[D.INPUT_COLUMNS].to_numpy(np.float32), yv=vaf["a"].to_numpy(np.float32),
        train_frame=trf, val_frame=vaf)


def slot_counts(arrs: dict, seg_len: int = 81) -> pd.DataFrame:
    """Row / chunk counts per (type, vehicle) from {type: ControllerArrays}."""
    rows = []
    for c, a in arrs.items():
        for v in VEHICLES:
            tr = a.train_frame[a.train_frame["follower_vehicle"].astype(str) == v]
            va = a.val_frame[a.val_frame["follower_vehicle"].astype(str) == v]
            rows.append({"controller": c, "vehicle": v, "train_rows": len(tr), "val_rows": len(va),
                         "train_rollout_chunks": len(D.make_chunks(tr, seg_len)),
                         "val_rollout_chunks": len(D.make_chunks(va, seg_len))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ vehicle-aware chunks / segments (V-emb)
def vehicle_chunks(frame: pd.DataFrame, seg_len: int = 81, dt: float = D.DT):
    """Same chunks, same order as stage1 data.make_chunks, plus the vehicle index of each chunk."""
    chunks, veh = [], []
    for _, g in frame.groupby(["run_id", "chunk_id"], sort=False, observed=True):
        g = g.sort_values("t")
        if len(g) < seg_len:
            continue
        if not np.allclose(np.diff(g["t"].to_numpy(dtype=np.float32)), dt, atol=0.02):
            continue
        v = vehicle_ids(g)
        if len(set(v.tolist())) != 1:
            raise ValueError("rollout chunk with several follower vehicles")
        chunks.append(g[D.ROLLOUT_COLUMNS].to_numpy(dtype=np.float32))
        veh.append(int(v[0]))
    return chunks, np.asarray(veh, np.int64)


def fixed_segments_v(chunks, veh, seg_len: int = 81, count: int = 256):
    """stage1 fixed_segments with the vehicle index of every kept segment -> ((m, seg_len, 5), (m,))."""
    cand, cv = [], []
    for chunk, v in zip(chunks, veh):
        last_start = len(chunk) - seg_len
        if last_start < 0:
            continue
        for start in np.linspace(0, last_start, num=min(4, last_start + 1), dtype=int):
            cand.append(chunk[start:start + seg_len])
            cv.append(v)
    if not cand:
        raise ValueError("No valid rollout segments in validation data")
    if len(cand) > count:
        idx = np.linspace(0, len(cand) - 1, count, dtype=int)
        cand, cv = [cand[i] for i in idx], [cv[i] for i in idx]
    return np.stack(cand), np.asarray(cv, np.int64)


def sample_segments_v(chunks, veh, count, rng, seg_len=81, dtype=np.float32):
    """stage1 sample_segments (identical rng call order) + vehicle index per segment."""
    out = np.empty((4, seg_len, count), dtype=dtype)
    vv = np.empty(count, np.int64)
    for i in range(count):
        j = rng.integers(0, len(chunks))
        chunk = chunks[j]
        start = rng.integers(0, len(chunk) - (seg_len - 1))
        out[:, :, i] = chunk[start:start + seg_len, :4].T
        vv[i] = veh[j]
    return out, vv


# ------------------------------------------------------------------ 12-slot system
class ClassSystem:
    """f(x[n,3], c[n] in 0..11) -> a[n]. slots: {(controller, vehicle): callable x[m,3] -> a[m]}.

    Slots that are the SAME object (e.g. one type net shared by all four vehicles) are evaluated in one call over
    all their rows, so a system whose 4 slots of a type all point to one net equals the stage-0 type system
    bit-for-bit."""

    def __init__(self, slots: dict):
        self.slots = dict(slots)
        groups = {}
        for (ctl, veh), f in self.slots.items():
            groups.setdefault(id(f), (f, []))[1].append(class_index(ctl, veh))
        self._groups = [(f, np.asarray(sorted(cl))) for f, cl in groups.values()]

    def __call__(self, x, c):
        x = np.asarray(x, dtype=np.float32)
        c = np.asarray(c)
        out = np.full(len(x), np.nan, dtype=np.float32)
        for f, cl in self._groups:
            m = np.isin(c, cl)
            if m.any():
                out[m] = f(x[m])
        return out


class EmbSystem:
    """Per-type V-emb nets: nets[type](x[m,3], veh[m]) ; c = type*4 + vehicle."""

    def __init__(self, nets: dict):
        self.nets = nets

    def __call__(self, x, c):
        x = np.asarray(x, dtype=np.float32)
        c = np.asarray(c)
        out = np.full(len(x), np.nan, dtype=np.float32)
        for ctl, f in self.nets.items():
            ti = TYPES.index(ctl)
            m = (c // N_VEH) == ti
            if m.any():
                out[m] = f(x[m], (c[m] % N_VEH).astype(np.int64))
        return out


# ------------------------------------------------------------------ replay wrapper
_CLASS_CACHE: dict = {}


def event_classes(pairs, events: pd.DataFrame):
    """(good, cls): positions of events whose recorded series can be extracted (stage0 batch order) and their
    class indices (type*4 + vehicle). Cached per event-id tuple."""
    events = events.reset_index(drop=True)
    key = (tuple(events.event_id.astype(str)), tuple(events.pair_id.astype(str)), len(pairs))
    if key not in _CLASS_CACHE:
        good = []
        for i, ev in events.iterrows():
            try:
                event_series(pairs, ev)
                good.append(i)
            except (ValueError, KeyError):
                pass
        cls = np.array([class_index(events.controller_type.iloc[i], events.follower_vehicle.iloc[i]) for i in good],
                       dtype=np.int64)
        _CLASS_CACHE[key] = (good, cls)
    return _CLASS_CACHE[key]


def replay_vehicle(system, pairs, events: pd.DataFrame, **kw):
    """Stage-0 canonical replay with the follower vehicle known per event. `system(x, c)` receives c in 0..11."""
    events = events.reset_index(drop=True)
    good, cls = event_classes(pairs, events)
    relabelled = events.copy()
    relabelled["controller_type"] = TYPES[0]

    def shim(x, c):
        if len(x) != len(cls):
            raise RuntimeError("replay batch size does not match the event class lookup")
        return system(x, cls)

    return replay_events(shim, pairs, relabelled, **kw)


# ------------------------------------------------------------------ diagnostics
def _spearman(a, b):
    a, b = pd.Series(a), pd.Series(b)
    if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return float(np.corrcoef(a.rank().to_numpy(), b.rank().to_numpy())[0, 1])


def vehicle_table(pred: pd.DataFrame, events: pd.DataFrame, label: str = "") -> pd.DataFrame:
    """Per (controller, vehicle): n, mean D, mean D_hat (non-failed scored pairs with a valid D) and within-vehicle
    Spearman(D_hat, D). `events` carries D, scored, controller_type, follower_vehicle (restricted to the split)."""
    key = ["event_id", "pair_id"]
    m = events[key + ["controller_type", "follower_vehicle", "D", "scored"]].merge(
        pred[key + ["D_hat"]], on=key, how="inner")
    m = m[m.scored.astype(bool) & m.D.notna()]
    rows = []
    for (c, v), g in m.groupby([m.controller_type.astype(str), m.follower_vehicle.astype(str)], sort=True):
        ok = g[np.isfinite(g.D_hat.to_numpy(float))]
        rows.append({"label": label, "controller": c, "vehicle": v, "n_pairs": len(g), "n_pred": len(ok),
                     "mean_D": float(g.D.mean()), "mean_Dhat": float(ok.D_hat.mean()) if len(ok) else float("nan"),
                     "bias": float(ok.D_hat.mean() - ok.D.mean()) if len(ok) else float("nan"),
                     "spearman_within": _spearman(ok.D_hat, ok.D)})
    return pd.DataFrame(rows)


def mean_within_spearman(tab: pd.DataFrame) -> pd.DataFrame:
    """Mean over vehicles of the within-vehicle Spearman, per controller and over all (controller, vehicle) cells."""
    g = tab.groupby("controller").spearman_within.mean().rename("mean_within_vehicle_spearman").reset_index()
    allrow = pd.DataFrame([{"controller": "all cells", "mean_within_vehicle_spearman": float(tab.spearman_within.mean())}])
    return pd.concat([g, allrow], ignore_index=True)
