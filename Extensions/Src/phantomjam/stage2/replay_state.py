"""Stateful canonical replay: Stage-0 replay semantics (stage0.replay_np.replay_events, called unchanged) for
models with  init_state(prehistory) / step(state, x, c) -> (a, state).

The stateful system is adapted to the Stage-0 model call `f(x[n,3], c[n])`: the adapter keeps the per-event state
across the sequential calls, so event_series boundaries, float32 state, clamp, R2 scoring and failure retention are
Stage 0's own code. Memoryless models wrapped as stateful give predictions identical to Stage 0.

Pre-history (permissible past; never any future follower data): the recorded follower samples of the same
run/position immediately before `window_start` on the contiguous 0.1 s grid (pairs.parquet), at most Lmax-1 of them.
  history model: window = [L-1 prehistory samples, sample at window_start]. If fewer than L-1 contiguous recorded
     predecessors exist: COLD START = pad by repeating the earliest available recorded sample (the first prehistory
     sample, or the window_start sample itself if there is no predecessor).
  lag model: a_{-1} = recorded `a` of the sample preceding window_start; if that sample is unavailable (no contiguous
     predecessor): recorded `a` at window_start itself (if finite), else 0. (`a_start` = recorded a at window_start is
     also provided for lag_init="first".)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0.replay_np import DT, TYPES, event_series, replay_events

A_SOURCES = ("prev", "a_at_start", "zero")


class StatefulSystem:
    """{controller type: bound stateful component}; dispatches batched events by controller index."""

    def __init__(self, nets: dict, types=TYPES):
        self.nets, self.types = nets, tuple(types)
        self.hist_len = max([getattr(n, "hist_len", 0) for n in nets.values()] + [0])

    def init_state(self, pre: dict, c):
        c = np.asarray(c)
        st = {}
        for i, t in enumerate(self.types):
            m = c == i
            if m.any():
                st[i] = (m, self.nets[t].init_state({k: v[m] for k, v in pre.items()}))
        return st

    def step(self, state, x, c=None):
        out = np.full(len(x), np.nan, dtype=np.float32)
        for i, (m, s) in list(state.items()):
            a, s2 = self.nets[self.types[i]].step(s, x[m], None)
            out[m] = a
            state[i] = (m, s2)
        return out, state


def wrap_memoryless(system) -> StatefulSystem:
    """Stage-0 SubhiSystem (or any per-type memoryless nets dict) -> StatefulSystem."""
    from phantomjam.stage2.nets import BoundMemoryless
    return StatefulSystem({t: BoundMemoryless(n) for t, n in system.nets.items()}, system.types)


class _Adapter:
    def __init__(self, system: StatefulSystem, pre: dict):
        self.system, self.pre, self.state = system, pre, None

    def __call__(self, x, c):
        if self.state is None:
            self.state = self.system.init_state(self.pre, c)
        a, self.state = self.system.step(self.state, x, c)
        return a


def build_prehistory(pairs: pd.DataFrame, events: pd.DataFrame, lmax: int) -> dict:
    """Arrays aligned with `events` rows: hist (n, lmax-1, 3) raw [gap, dv, v] oldest first (cold-start padded),
    n_avail (recorded contiguous predecessors found, capped at lmax-1), a_prev, a_start, a_src (index into A_SOURCES)."""
    n, P = len(events), max(lmax - 1, 0)
    hist = np.zeros((n, P, 3))
    n_avail = np.zeros(n, np.int64)
    a_prev, a_start = np.zeros(n), np.zeros(n)
    a_src = np.full(n, 2, np.int64)
    ok = np.zeros(n, bool)
    cache = {}
    for i, ev in enumerate(events.itertuples(index=False)):
        key = (ev.run_id, ev.position)
        if key not in cache:
            f = pairs[(pairs.run_id == ev.run_id) & (pairs.position == ev.position)].sort_values("t").drop_duplicates("t")
            cache[key] = (f.t.to_numpy(float), f[["gap", "dv", "v"]].to_numpy(float), f.a.to_numpy(float))
        t, g, a = cache[key]
        j = int(np.argmin(np.abs(t - ev.window_start)))
        if abs(t[j] - ev.window_start) > 1e-4:
            continue                                        # boundary missing: the replay itself will report failure
        ok[i] = True
        m = 0
        while m < max(P, 1) and j - m - 1 >= 0 and abs((t[j - m] - t[j - m - 1]) - DT) < 1e-5:
            m += 1
        n_avail[i] = m
        if P:
            rows = g[j - m:j]
            first = g[j - m] if m > 0 else g[j]
            hist[i, :P - m] = first
            hist[i, P - m:] = rows
        a_start[i] = a[j] if np.isfinite(a[j]) else 0.0
        if m >= 1 and np.isfinite(a[j - 1]):
            a_prev[i], a_src[i] = a[j - 1], 0
        elif np.isfinite(a[j]):
            a_prev[i], a_src[i] = a[j], 1
        else:
            a_prev[i], a_src[i] = 0.0, 2
    return {"hist": hist, "n_avail": n_avail, "a_prev": a_prev, "a_start": a_start, "a_src": a_src, "ok": ok}


def replay_events_stateful(system: StatefulSystem, pairs, events, return_trajectories=False, version=4,
                           dtype=np.float32, prehistory=None):
    """Same output as stage0 replay_events plus columns prehist_avail (recorded predecessors found) and
    a_prev_source. `prehistory` may be passed to avoid recomputation (must be built from the same events)."""
    events = events.reset_index(drop=True)
    good = []
    for i, ev in events.iterrows():
        try:
            event_series(pairs, ev)
            good.append(i)
        except (ValueError, KeyError):
            pass
    pre_all = prehistory or build_prehistory(pairs, events, system.hist_len + 1)
    sel = np.array(good, dtype=int)
    pre = {k: np.asarray(v)[sel] for k, v in pre_all.items()}
    pre["hist"] = pre["hist"].astype(dtype)
    pre["a_prev"], pre["a_start"] = pre["a_prev"].astype(dtype), pre["a_start"].astype(dtype)
    res = replay_events(_Adapter(system, pre), pairs, events, return_trajectories=return_trajectories,
                        version=version, dtype=dtype)
    pred, traj = res if return_trajectories else (res, None)
    pred["prehist_avail"] = -1
    pred["a_prev_source"] = ""
    pred.loc[sel, "prehist_avail"] = pre["n_avail"]
    pred.loc[sel, "a_prev_source"] = [A_SOURCES[k] for k in pre["a_src"]]
    return (pred, traj) if return_trajectories else pred


def policy_counts(pairs, events, L: int | None = None) -> pd.DataFrame:
    """Cold-start policy usage per split. history (window L): 'full' (L-1 recorded predecessors), 'padded'
    (some, repeated earliest), 'padded_start_only' (none: window_start sample repeated). lag: a_prev source."""
    ev = events.reset_index(drop=True)
    rows = []
    pre = build_prehistory(pairs, ev, (L or 2))
    for split in sorted(ev.split.unique()):
        m = (ev.split == split).to_numpy() & pre["ok"]
        r = {"split": split, "events": int(m.sum()),
             "lag_prev": int((pre["a_src"][m] == 0).sum()), "lag_a_at_start": int((pre["a_src"][m] == 1).sum()),
             "lag_zero": int((pre["a_src"][m] == 2).sum())}
        if L:
            av = pre["n_avail"][m]
            r.update(hist_L=L, hist_full=int((av >= L - 1).sum()), hist_padded=int(((av > 0) & (av < L - 1)).sum()),
                     hist_padded_start_only=int((av == 0).sum()))
        rows.append(r)
    return pd.DataFrame(rows)

