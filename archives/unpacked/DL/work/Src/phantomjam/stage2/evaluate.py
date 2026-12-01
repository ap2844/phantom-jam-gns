"""python -m phantomjam.stage2.evaluate --config Configs/stage2/candidates.toml [--out Results/stage2]
                                       [--vs-stage1 U-roll ...] [--stage1-dir Results/stage1]

Mirrors stage1.evaluate (same splits, Stage-0 score function and strict paired event bootstrap, seed ensembles, fallback
configs, Subhi monotone checkpoints as comparator) but replays with the STATEFUL canonical replay
(stage2.replay_state, pre-history from recorded past samples, cold-start policy counts reported).
`--vs-stage1 NAME` (repeatable, default U-roll) additionally compares every config, per seed and as ensemble, against the
per-pair predictions Stage 1 wrote to <stage1-dir>/predictions/NAME_seed{s}.csv / NAME_ensemble.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0 import compare as cp, s1_data
from phantomjam.stage0.common import TYPES, jsonable
from phantomjam.stage0.replay_np import replay_events
from phantomjam.stage1.evaluate import KEY, SPLITS, SUBHI, _norm, ensemble, md_table, subhi_systems
from phantomjam.stage2.nets import model_from_npz
from phantomjam.stage2.replay_state import StatefulSystem, build_prehistory, policy_counts, replay_events_stateful
from phantomjam.stage2.sweep import load_config
from phantomjam.stage2.train import is_complete, run_dir

WORK = Path(__file__).resolve().parents[3]
OUT = WORK / "Results" / "stage2"
S1_OUT = WORK / "Results" / "stage1"
PRED_COLS = ["D_hat", "failed", "non_positive_gap", "still_falling", "failure_reason", "speed_rmse", "gap_rmse"]


def load_component(d: Path):
    z = np.load(d / "params.npz")
    model, params = model_from_npz(z, np.float32)
    return model.bound(params)


def build_systems(cfg: dict, root: Path, notes: list) -> dict:
    runs = {r["id"]: r for r in cfg["runs"]}
    systems = {}
    for r in cfg["runs"]:
        for s in r["seeds"]:
            nets, src, fb_used = {}, {}, []
            for c in TYPES:
                d = run_dir(root, r["id"], c, s)
                if is_complete(d):
                    nets[c], src[c] = load_component(d), r["id"]
                    continue
                fb = r.get("fallback_config")
                fd = run_dir(root, fb, c, s) if fb else None
                if fb and fb in runs and is_complete(fd):
                    nets[c], src[c] = load_component(fd), fb
                    fb_used.append(c)
            if set(nets) != set(TYPES):
                notes.append(f"SKIPPED {r['id']} seed {s}: missing controller nets {sorted(set(TYPES) - set(nets))}")
                continue
            if all(v == r["id"] for v in src.values()):
                label = r["id"]
            else:
                own = sorted(c for c in TYPES if src[c] == r["id"])
                label = f"{r['id']} ({'+'.join(own) or 'none'} only; {'/'.join(fb_used)} nets from {r['fallback_config']})"
                notes.append(f"{r['id']} seed {s}: composite system, own nets for {own}, "
                             f"{fb_used} borrowed from {r['fallback_config']}")
            if not any(v == r["id"] for v in src.values()):
                notes.append(f"SKIPPED {r['id']} seed {s}: no own nets")
                continue
            systems[(r["id"], s)] = (label, StatefulSystem(nets))
    return systems


def load_stage1_preds(s1_dir: Path, name: str, key) -> pd.DataFrame | None:
    f = s1_dir / "predictions" / (f"{name}_ensemble.csv" if key == "ens" else f"{name}_seed{key}.csv")
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df["failure_reason"] = df["failure_reason"].astype(object).fillna("") if "failure_reason" in df else ""
    return _norm(df[KEY + [c for c in PRED_COLS if c in df.columns]])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage2/candidates.toml")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stage1-dir", default=str(S1_OUT))
    ap.add_argument("--vs-stage1", action="append", default=None, help="Stage-1 config name (repeatable); default U-roll")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-paired", type=int, default=1000)
    a = ap.parse_args(argv)
    t0 = time.time()
    out, s1dir = Path(a.out), Path(a.stage1_dir)
    vs1 = a.vs_stage1 or ["U-roll"]
    cfg = load_config(a.config)
    notes: list = []
    pairs = pd.read_parquet(s1_data.PAIRS)
    events = pd.read_parquet(s1_data.EVENTS).reset_index(drop=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    meta = events[["event_id", "pair_id", "controller_type", "D", "scored", "split"]]

    systems = build_systems(cfg, out, notes)
    seeds_all = sorted({s for (_, s) in systems})
    sub = subhi_systems(sorted(set(seeds_all) | {0, 1, 2, 3, 4}), notes)
    lmax = max([sysm.hist_len for _, sysm in systems.values()] + [0]) + 1
    pre = build_prehistory(pairs, events, lmax)

    preds, labels = {}, {}
    for s, sysm in sub.items():
        preds[(SUBHI, s)] = _norm(replay_events(sysm, pairs, events))
        labels[(SUBHI, s)] = "Subhi monotone checkpoint (canonical replay)"
    for (cid, s), (label, sysm) in systems.items():
        pr = replay_events_stateful(sysm, pairs, events, prehistory=pre)
        preds[(cid, s)] = _norm(pr)
        labels[(cid, s)] = label
    cfg_ids = [r["id"] for r in cfg["runs"] if any(k[0] == r["id"] for k in systems)]
    seeds_of = {cid: sorted(s for (c, s) in systems if c == cid) for cid in cfg_ids}
    ens = {}
    for cid in cfg_ids:
        ens[(cid, "ens")] = ensemble([preds[(cid, s)] for s in seeds_of[cid]])
        labels[(cid, "ens")] = f"{labels[(cid, seeds_of[cid][0])].split(' (')[0]} seed-mean ensemble (n={len(seeds_of[cid])})"
        have = [s for s in seeds_of[cid] if (SUBHI, s) in preds]
        if have:
            ens[(SUBHI, "ens", cid)] = ensemble([preds[(SUBHI, s)] for s in have])
    if sub:
        ens[(SUBHI, "ens")] = ensemble([preds[(SUBHI, s)] for s in sorted(sub)])
        labels[(SUBHI, "ens")] = f"Subhi monotone seed-mean ensemble (n={len(sub)})"
    allp = {**preds, **{k: v for k, v in ens.items() if len(k) == 2}}
    for k, p in allp.items():
        name = f"{k[0]}_seed{k[1]}" if k[1] != "ens" else f"{k[0]}_ensemble"
        meta.merge(p, on=KEY, how="left", validate="one_to_one").to_csv(out / "predictions" / f"{name}.csv", index=False)

    # ------------------------------------------------------------------ cold-start accounting
    cold = {"history_policy": {f"L{L}": policy_counts(pairs, events, L).to_dict("records")
                               for L in sorted({r["history_len"] for r in cfg["runs"] if r["model"] == "history"})},
            "lag_policy": policy_counts(pairs, events, None).to_dict("records")}
    (out / "cold_start_counts.json").write_text(json.dumps(jsonable(cold), indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ scores
    sets = {name: events[events.split.isin(sp)] for name, sp in SPLITS.items()}
    rows = []
    for k, p in allp.items():
        for sname, ev in sets.items():
            sp = p.merge(ev[KEY], on=KEY, how="inner")
            extra = {"config_id": k[0], "seed": "ensemble" if k[1] == "ens" else k[1], "split": sname}
            rows.extend(cp.table_rows(labels[k], sp, ev, a.n_boot, extra))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    # ------------------------------------------------------------------ paired bootstraps
    cf, cfinfo = None, {}
    try:
        from phantomjam.stage0 import comparators as cm
        cf, cfinfo = cm.load_cf_baseline(sets["test"])
    except Exception as exc:
        notes.append(f"cf baseline not loaded: {exc}")
    paired = []

    def pb(model_key, a_df, b_df, split, comp_label):
        ev = sets[split]
        ent = {"model": labels.get(model_key, str(model_key)), "model_config": model_key[0],
               "seed": "ensemble" if model_key[1] == "ens" else model_key[1], "comparator": comp_label, "split": split}
        try:
            req = cp.required_events(ev)[KEY]
            res = cp.paired_bootstrap(ev, a_df.merge(req, on=KEY, how="inner"), b_df.merge(req, on=KEY, how="inner"),
                                      ent["model"], comp_label, n_boot=a.n_boot_paired)
            ent.update(groups=res["groups"], n_boot=res["n_boot"], bootstrap_seed=res["seed"], status="ok")
        except cp.PairedKeyError as exc:
            ent.update(status="UNAVAILABLE", reason=str(exc))
        paired.append(ent)

    s1_cache = {}
    for cid in cfg_ids:
        for sk in seeds_of[cid] + ["ens"]:
            mk = (cid, sk)
            ma = preds[mk] if sk != "ens" else ens[mk]
            for split in ("dev", "test"):
                if sk != "ens" and (SUBHI, sk) in preds:
                    pb(mk, ma, preds[(SUBHI, sk)], split, f"{SUBHI} seed{sk}")
                elif sk == "ens" and (SUBHI, "ens", cid) in ens:
                    pb(mk, ma, ens[(SUBHI, "ens", cid)], split, f"{SUBHI} ensemble (same seeds)")
                for nm in vs1:
                    if (nm, sk) not in s1_cache:
                        s1_cache[(nm, sk)] = load_stage1_preds(s1dir, nm, sk)
                    sp1 = s1_cache[(nm, sk)]
                    if sp1 is not None:
                        pb(mk, ma, sp1, split, f"stage1:{nm} " + ("ensemble" if sk == "ens" else f"seed{sk}"))
            if cf is not None:
                pb(mk, ma, _norm(cf), "test", "cf_stability_mlp_unconstrained (supplied)")
    for nm in vs1:
        if not any(v is not None for (n_, _), v in s1_cache.items() if n_ == nm):
            notes.append(f"Stage-1 comparator '{nm}': no prediction files in {s1dir / 'predictions'} (comparison skipped)")
    if cf is None:
        notes.append("cf baseline comparison BLOCKED: Inputs/cf_baseline_predictions.json not present")
    (out / "paired_bootstrap.json").write_text(json.dumps(jsonable(paired), indent=1, allow_nan=False), encoding="utf-8")
    prow = []
    for e in paired:
        for g, r in (e.get("groups") or {}).items():
            prow.append({"model_config": e["model_config"], "seed": e["seed"], "comparator": e["comparator"],
                         "split": e["split"], "group": g, "n_pairs": r["n_pairs"],
                         "spearman_model": r["spearman_a"], "spearman_comp": r["spearman_b"],
                         "spearman_diff": r["spearman_diff"], "spearman_diff_lo": r["spearman_diff_lo"],
                         "spearman_diff_hi": r["spearman_diff_hi"], "mae_diff": r["mae_diff"],
                         "mae_diff_lo": r["mae_diff_lo"], "mae_diff_hi": r["mae_diff_hi"]})
    pdf = pd.DataFrame(prow)
    pdf.to_csv(out / "paired_summary.csv", index=False)

    # ------------------------------------------------------------------ markdown
    L = ["# Stage 2 summary", "",
         f"Config: `{a.config}`. Stateful canonical numpy replay (events_v4), Stage-0 score function, n_boot={a.n_boot} "
         f"(CIs) / {a.n_boot_paired} (paired). Splits: train, val, dev = train+val (model-selection score), test (all reported).",
         "dev/train/val events are in-sample for the acceleration objective; the closed-loop D is not a training target.",
         "Pre-history = recorded past samples before window_start; cold-start counts: `cold_start_counts.json`.", ""]
    if notes:
        L += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    ok = summary[summary.score_status.astype(str).eq("available")]
    for sname in ("dev", "test"):
        L += [f"## Seed-mean of per-seed scores, split = {sname}", ""]
        per = ok[(ok.split == sname) & (ok.seed.astype(str) != "ensemble")]
        agg = (per.groupby(["config_id", "group"], sort=False)
               .agg(n_seeds=("seed", "nunique"), spearman_mean=("spearman", "mean"), spearman_min=("spearman", "min"),
                    spearman_max=("spearman", "max"), mae_mean=("mae", "mean")).reset_index())
        e = ok[(ok.split == sname) & (ok.seed.astype(str) == "ensemble")][["config_id", "group", "spearman", "mae"]]
        agg = agg.merge(e.rename(columns={"spearman": "ens_spearman", "mae": "ens_mae"}), on=["config_id", "group"], how="left")
        for g in ("overall", "human", "ACC-min", "ACC-max"):
            L += [f"### {g}", "", md_table(agg[agg.group == g], ["config_id", "n_seeds", "spearman_mean", "spearman_min",
                                                               "spearman_max", "mae_mean", "ens_spearman", "ens_mae"],
                                           {"mae_mean": "{:.4f}", "ens_mae": "{:.4f}"}), ""]
    L += ["## Paired bootstrap, pooled (model - comparator)", ""]
    if len(pdf):
        L += [md_table(pdf[pdf.group == "overall"],
                       ["model_config", "seed", "comparator", "split", "n_pairs", "spearman_diff", "spearman_diff_lo",
                        "spearman_diff_hi", "mae_diff", "mae_diff_lo", "mae_diff_hi"],
                       {"mae_diff": "{:+.4f}", "mae_diff_lo": "{:+.4f}", "mae_diff_hi": "{:+.4f}"}), ""]
    L += ["Per-controller paired results: `paired_summary.csv`, `paired_bootstrap.json`. Per-pair predictions: `predictions/`.", ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print(f"evaluate done in {time.time() - t0:.0f}s: {len(summary)} score rows, {len(paired)} paired comparisons; notes={len(notes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

