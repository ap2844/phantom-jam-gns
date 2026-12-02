"""Leave-one-run-out (D1) fold construction on the frozen Stage-1 data pipeline.

Folds = AstaZero run_ids holding dev (train/val split) events with valid D (scored & D notna).
For fold r only the controller c(r) of run r is retrained; run r's rows leave BOTH its training and validation data
and run r's events leave the event-loss set. Normalisation mean/std are recomputed on the fold's training rows.
Test rows (_base_split == "test") and test events are never used.

Fallbacks (documented, reported per fold):
 (V) validation rows only from the held-out run (ACC-min: configured val split = platoon8). Validation is
     re-carved with the Subhi time-block rule (last 15 % of the run's train chunk span, 60 s buffer removed from
     training) from the NEXT eligible training run of that controller in sorted run_id order (cyclic).
 (B) the controller has NO other training run (human: platoon3, ACC-max: platoon4 hold ALL train+val rows in one
     run), so leave-run-out is impossible. The fold becomes BLOCKED leave-one-event-out inside the run: one
     sub-fit per event_id (all 4 positions held out); every chunk of the controller overlapping
     [window_start - 60 s, foll_search_end + 60 s] of that event is removed from training and validation (whole
     60 s chunks, so remaining chunks keep a regular time grid). The validation block definition is otherwise
     unchanged. This is weaker than run-level CV (same run/driver remains in training) - labelled as such.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.config import load_config
from phantomjam.splits import assign_split
from phantomjam.stage0 import s1_data, subhi_data as sd
from phantomjam.stage1 import data as D
from phantomjam.stage4 import event_loss as EL

BUFFER_S = 60.0
DEV_SPLITS = ("train", "val")


def load_inputs():
    pairs = pd.read_parquet(s1_data.PAIRS)
    events = pd.read_parquet(s1_data.EVENTS).reset_index(drop=True)
    cfg = load_config("Configs/splits/by_run_time_blocks.toml")
    frame = pairs.copy()
    frame["_base_split"] = assign_split(pairs, cfg).reindex(frame.index)
    return pairs, events, frame


def valid_mask(events: pd.DataFrame) -> pd.Series:
    return events.scored.astype(bool) & events.D.notna()


# ------------------------------------------------------------------ fold-specific controller data
def _chunk_spans(frame):
    return frame.groupby(["run_id", "chunk_id"], observed=True)["t"].agg(t0="min", t1="max").reset_index()


def _drop_chunks(frame: pd.DataFrame, spans: list) -> pd.DataFrame:
    """Remove whole chunks of frame overlapping any (run_id, t0, t1)."""
    if not spans or frame.empty:
        return frame
    cs = _chunk_spans(frame)
    bad = np.zeros(len(cs), bool)
    for run, a, b in spans:
        bad |= ((cs.run_id.astype(str) == run) & (cs.t0 <= b) & (cs.t1 >= a)).to_numpy()
    keys = set(zip(cs.run_id[bad].astype(str), cs.chunk_id[bad].astype(str)))
    if not keys:
        return frame
    k = pd.MultiIndex.from_arrays([frame.run_id.astype(str), frame.chunk_id.astype(str)])
    return frame[~k.isin(keys)]


def prepare_fold_data(frame: pd.DataFrame, controller: str, drop_run: str | None = None,
                      drop_spans: list | None = None, val_run: str | None = None) -> sd.ControllerData:
    """sd.prepare_controller_data with optional (a) run removal, (b) chunk-span removal, (c) validation re-carved
    from `val_run`. With no options the result equals sd.prepare_controller_data."""
    ctl = frame[frame["controller_type"] == controller].copy()
    if drop_run is not None:
        ctl = ctl[ctl["run_id"].astype(str) != drop_run]
    empty = pd.DataFrame(columns=ctl.columns)
    if val_run is not None:
        early, buffer = sd.carve_early_stopping_block(ctl, controller, val_run)
        validation, source = early.copy(), f"time-block validation (fallback): {val_run}"
    elif controller == "ACC-min":
        validation, early, buffer = ctl[ctl["_base_split"] == "val"].copy(), empty, empty
        source = "configured validation split"
    else:
        run_id = sd.EARLY_STOPPING_RUNS[controller]
        early, buffer = sd.carve_early_stopping_block(ctl, controller, run_id)
        validation, source = early.copy(), f"time-block validation: {run_id}"
    train = ctl[ctl["_base_split"] == "train"].copy()
    train = train.drop(index=early.index.union(buffer.index))
    test = ctl[ctl["_base_split"] == "test"].copy()
    if drop_spans:
        v_before = validation
        train, validation, buffer = (_drop_chunks(x, drop_spans) for x in (train, validation, buffer))
        if validation.empty:      # every validation chunk overlaps the held-out event: keep them (flagged)
            validation = v_before
            source += " [LEAK: validation chunks overlap the held-out event, kept so early stopping has data]"
    if train.empty:
        raise ValueError(f"Training set is empty for {controller}")
    if validation.empty:
        raise ValueError(f"Validation set is empty for {controller}")
    xt = train[sd.INPUT_COLUMNS].to_numpy(dtype=np.float64)
    mean, std = xt.mean(0), xt.std(0)
    if not (np.all(np.isfinite(mean)) and np.all(std > 1e-8)):
        raise ValueError(f"bad input statistics for {controller}")
    return sd.ControllerData(controller, train, validation, test, ctl[ctl["_base_split"] == "excluded"].copy(),
                             buffer, mean.astype(np.float32), std.astype(np.float32), source)


def to_arrays(d: sd.ControllerData) -> D.ControllerArrays:
    return D.ControllerArrays(
        name=d.controller_type, mean=d.input_mean, std=d.input_std,
        Xtr=d.train[D.INPUT_COLUMNS].to_numpy(dtype=np.float32), ytr=d.train["a"].to_numpy(dtype=np.float32),
        Xv=d.validation[D.INPUT_COLUMNS].to_numpy(dtype=np.float32), yv=d.validation["a"].to_numpy(dtype=np.float32),
        train_frame=d.train, val_frame=d.validation)


# ------------------------------------------------------------------ fold table
def build_folds(events: pd.DataFrame, frame: pd.DataFrame) -> list:
    """List of fold dicts; each has sub-fits ("subs") with the data-construction options and held-out events."""
    ok = events[events.split.isin(DEV_SPLITS) & valid_mask(events)]
    dev = events[events.split.isin(DEV_SPLITS)]
    folds = []
    for run in sorted(ok.run_id.astype(str).unique()):
        ctls = dev[dev.run_id.astype(str) == run].controller_type.astype(str).unique()
        if len(ctls) != 1:
            raise ValueError(f"run {run} has several controllers {ctls}; per-run fold undefined")
        c = ctls[0]
        ctl_rows = frame[frame["controller_type"] == c]
        train_runs = sorted(ctl_rows[ctl_rows["_base_split"] == "train"].run_id.astype(str).unique())
        val_rows_runs = (sorted(ctl_rows[ctl_rows["_base_split"] == "val"].run_id.astype(str).unique())
                         if c == "ACC-min" else [sd.EARLY_STOPPING_RUNS[c]])
        other_train = [r for r in train_runs if r != run]
        fold = {"fold_id": run, "run_id": run, "controller": c, "subs": []}
        if other_train:
            fold["kind"] = "run"
            val_run = None
            note = "validation unchanged"
            if run in val_rows_runs:
                nxt = [r for r in other_train if r > run] or other_train
                val_run = nxt[0]
                note = f"validation re-carved from {val_run} (15% time block, 60 s buffer)"
            fold["subs"].append({"sub_id": "run", "drop_run": run, "drop_spans": [], "val_run": val_run,
                                 "held_run": run, "held_event_ids": [], "val_note": note})
        else:
            fold["kind"] = "event_block"
            for eid in sorted(dev[dev.run_id.astype(str) == run].event_id.astype(str).unique()):
                e = dev[dev.event_id.astype(str) == eid]
                span = (run, float(e.window_start.min()) - BUFFER_S, float(e.foll_search_end.max()) + BUFFER_S)
                fold["subs"].append({"sub_id": eid.split("_")[-1], "drop_run": None, "drop_spans": [span],
                                     "val_run": None, "held_run": None, "held_event_ids": [eid],
                                     "val_note": "validation block unchanged except chunks overlapping the held-out event"})
        folds.append(fold)
    return folds


def sub_event_sets(pairs, events: pd.DataFrame, controller: str, sub: dict, dtype=np.float32):
    """(train EventBatch, val EventBatch) for one sub-fit: controller's train/val events minus held-out ones."""
    e = events[events.controller_type.astype(str) == controller]
    if sub.get("held_run"):
        e = e[e.run_id.astype(str) != sub["held_run"]]
    if sub.get("held_event_ids"):
        e = e[~e.event_id.astype(str).isin(sub["held_event_ids"])]
    tr = EL.build_event_batch(pairs, e[e.split == "train"], controller, dtype)
    va = EL.build_event_batch(pairs, e[e.split == "val"], controller, dtype)
    return tr, va


def held_rows(events: pd.DataFrame, fold: dict, sub: dict) -> pd.DataFrame:
    """All dev event rows (any D validity) held out by this sub-fit."""
    dev = events[events.split.isin(DEV_SPLITS)]
    if sub.get("held_run"):
        return dev[dev.run_id.astype(str) == sub["held_run"]]
    return dev[dev.event_id.astype(str).isin(sub["held_event_ids"])]


def fold_table(pairs, events, frame, dtype=np.float32) -> pd.DataFrame:
    rows = []
    for f in build_folds(events, frame):
        for s in f["subs"]:
            d = prepare_fold_data(frame, f["controller"], s["drop_run"], s["drop_spans"], s["val_run"])
            tr, va = sub_event_sets(pairs, events, f["controller"], s, dtype)
            h = held_rows(events, f, s)
            ch = len(D.make_chunks(d.train, 81))
            vspan = d.validation.groupby("run_id", observed=True).t.agg(["min", "max"])
            ov = 0
            for _, m in tr.meta.iterrows():
                for run, r in vspan.iterrows():
                    if run == m.run_id and m.window_start <= r["max"] and m.search_end >= r["min"]:
                        ov += 1
                        break
            rows.append({"fold": f["fold_id"], "controller": f["controller"], "kind": f["kind"], "sub": s["sub_id"],
                         "train_rows": len(d.train), "val_rows": len(d.validation), "train_rollout_chunks": ch,
                         "train_event_pairs": len(tr), "val_event_pairs": len(va), "held_out_rows_scored": len(h),
                         "held_out_valid_D_pairs": int(valid_mask(h).sum()),
                         "train_events_overlapping_val_time": ov, "val_note": s["val_note"], "validation_source": d.validation_source})
    return pd.DataFrame(rows)


