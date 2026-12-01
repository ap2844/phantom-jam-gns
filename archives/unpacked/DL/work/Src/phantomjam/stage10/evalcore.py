"""Loading stage-10 (and stage-1 / 6) nets, key-conditioned replay (follower / leader / pair / type), ensembles, CV-dev predictions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0.common import TYPES
from phantomjam.stage0.replay_np import event_series, replay_events
from phantomjam.stage1.evaluate import _norm, ensemble
from phantomjam.stage10 import train as T

KEY = ["event_id", "pair_id"]
_CLS_CACHE: dict = {}
_SER_CACHE: dict = {}


def _install_series_cache():
    """Cache stage-0 `event_series` (pure function of the pair table and the event row) inside replay_events: replaying the
    same 236 events hundreds of times (AR(1) draws, many nets) otherwise spends most time re-filtering the 539k-row table."""
    from phantomjam.stage0 import replay_np
    if getattr(replay_np.event_series, "_stage10_cached", False):
        return
    orig = replay_np.event_series

    def cached(pairs, event):
        end = float(event.foll_search_end if "foll_search_end" in event else event.window_end)
        k = (id(pairs), str(event.run_id), int(event.position), float(event.window_start), end)
        if k not in _SER_CACHE:
            _SER_CACHE[k] = orig(pairs, event)
        return _SER_CACHE[k]
    cached._stage10_cached = True
    replay_np.event_series = cached


_install_series_cache()


class KeyedSystem:
    """f(x[n,3], c[n]) -> a[n]; slots {class int: callable}. Identical callables are evaluated in one call."""

    def __init__(self, slots: dict):
        groups = {}
        for c, f in slots.items():
            groups.setdefault(id(f), (f, []))[1].append(c)
        self._groups = [(f, np.asarray(sorted(cl))) for f, cl in groups.values()]

    def __call__(self, x, c):
        x = np.asarray(x, dtype=np.float32)
        out = np.full(len(x), np.nan, dtype=np.float32)
        for f, cl in self._groups:
            m = np.isin(c, cl)
            if m.any():
                out[m] = f(x[m])
        return out


def class_int(ctl: str, key, keymode: str) -> int:
    ks = T.slot_keys(keymode)
    return TYPES.index(ctl) * len(ks) + ks.index(key)


def event_cls(pairs, events: pd.DataFrame, keymode: str):
    events = events.reset_index(drop=True)
    ck = (keymode, tuple(events.event_id.astype(str)), tuple(events.pair_id.astype(str)), len(pairs))
    if ck not in _CLS_CACHE:
        good = []
        for i, ev in events.iterrows():
            try:
                event_series(pairs, ev)
                good.append(i)
            except (ValueError, KeyError):
                pass
        cls = np.array([class_int(str(events.controller_type.iloc[i]),
                                  T.key_of_event(keymode, str(events.follower_vehicle.iloc[i]), str(events.leader_vehicle.iloc[i])),
                                  keymode) for i in good], dtype=np.int64)
        _CLS_CACHE[ck] = (good, cls)
    return _CLS_CACHE[ck]


def replay_keyed(system, pairs, events: pd.DataFrame, keymode: str, **kw) -> pd.DataFrame:
    """Stage-0 canonical replay with the slot class of every event known (c ignored by the shim)."""
    events = events.reset_index(drop=True)
    _, cls = event_cls(pairs, events, keymode)

    def shim(x, c):
        if len(x) != len(cls):
            raise RuntimeError("replay batch size does not match the event class lookup")
        return system(x, cls)

    return replay_events(shim, pairs, events, **kw)


def load_slots(entry: dict, root: Path, controller: str, seed: int, prefix: str = "", ckpt: str = "sel"):
    """{slot key: BoundNet} for one (config, controller, seed) or None if any slot is missing."""
    d = {k: T.run_dir(root, entry["id"], prefix + T.slot_name(controller, k, seed)) for k in T.slot_keys(entry["key"])}
    if not all(T.is_complete(p) for p in d.values()):
        return None
    if ckpt == "final" and not all((p / "params_final.npz").exists() for p in d.values()):
        return None
    return {k: T.load_g(p, ckpt) for k, p in d.items()}


def build_system(keymode: str, parts: dict) -> KeyedSystem:
    return KeyedSystem({class_int(c, k, keymode): f for c, per in parts.items() for k, f in per.items()})


def full_predictions(entry: dict, root: Path, seed: int, pairs, events, ckpt: str = "sel", notes=None, **kw):
    parts = {c: load_slots(entry, root, c, seed, "", ckpt) for c in TYPES}
    miss = [c for c, o in parts.items() if o is None]
    if miss:
        if notes is not None:
            notes.append(f"{entry['id']} seed {seed} [{ckpt}]: missing fits for {miss}")
        return None
    return _norm(replay_keyed(build_system(entry["key"], parts), pairs, events, entry["key"], **kw))


def cv_predictions(entry: dict, root: Path, seed: int, folds: list, pairs, events, ckpt: str = "sel", notes=None,
                   partial: bool = False):
    from phantomjam.stage4 import folds as F
    parts = []
    for f in folds:
        if f["controller"] not in entry["controllers"]:
            continue
        for sub in f["subs"]:
            pre = f"{f['fold_id']}__{sub['sub_id']}__"
            obj = load_slots(entry, Path(root) / "cv", f["controller"], seed, pre, ckpt)
            if obj is None:
                if notes is not None:
                    notes.append(f"CV {entry['id']} seed {seed}: missing fit {pre}{f['controller']}")
                return None
            h = F.held_rows(events, f, sub).reset_index(drop=True)
            parts.append(replay_keyed(build_system(entry["key"], {f["controller"]: obj}), pairs, h, entry["key"]))
    pred = pd.concat(parts, ignore_index=True)
    dev = events[events.split.isin(F.DEV_SPLITS)]
    if not partial and (pred.duplicated(KEY).any() or len(pred.merge(dev[KEY], on=KEY)) != len(dev) or len(pred) != len(dev)):
        raise RuntimeError("CV-dev predictions do not cover every dev event row exactly once")
    return _norm(pred)


def write_pred(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def read_pred(path: Path):
    if not Path(path).exists():
        return None
    df = pd.read_csv(path)
    if "failure_reason" in df:
        df["failure_reason"] = df["failure_reason"].astype(object).fillna("")
    return _norm(df)


def sp(a, b) -> float:
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2:
        return float("nan")
    return float(np.corrcoef(a.rank().to_numpy(), b.rank().to_numpy())[0, 1])


__all__ = ["KeyedSystem", "replay_keyed", "load_slots", "build_system", "full_predictions", "cv_predictions", "write_pred",
           "read_pred", "sp", "ensemble", "KEY"]

