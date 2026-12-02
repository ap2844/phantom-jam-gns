"""python -m phantomjam.stage1.evaluate --config Configs/stage1/ablation.toml [--out Results/stage1]

Builds per-(config, seed) systems {human, ACC-min, ACC-max}, runs the Stage-0 canonical replay on ALL
train/val/test events (events_v4), scores per split (train, val, dev = train+val pooled, test) with the Stage-0
score function, and runs the Stage-0 strict paired event bootstrap of every config's seed ensemble and each seed
against (a) Subhi's monotone checkpoints (same seeds / same seed set), (b) the U-roll reproduction when it exists,
(c) the cf-stability baseline when Inputs/cf_baseline_predictions.json exists (test only).
A system whose controller nets are missing is skipped with a note, unless the config names a `fallback_config`:
then the missing controllers' nets of the same seed are taken from that config and the system is labelled.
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
from phantomjam.stage0.common import CKPT_DIR, INPUTS, TYPES, jsonable
from phantomjam.stage0.nets import MonotoneNet, SubhiSystem
from phantomjam.stage0.ptload import load_pt
from phantomjam.stage0.replay_np import replay_events
from phantomjam.stage1.nets import AccNet, BoundNet
from phantomjam.stage1.sweep import load_config
from phantomjam.stage1.train import is_complete, run_dir

OUT = Path(__file__).resolve().parents[3] / "Results" / "stage1"
KEY = ["event_id", "pair_id"]
SPLITS = {"train": ["train"], "val": ["val"], "dev": ["train", "val"], "test": ["test"]}
SUBHI = "subhi_monotone"


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "failed" not in df:
        df["failed"] = ~np.isfinite(df["D_hat"].to_numpy(float))
    if "failure_reason" not in df:
        df["failure_reason"] = np.where(df["failed"], "non-finite or missing prediction", "")
    return df


def ensemble(preds: list) -> pd.DataFrame:
    base = preds[0][KEY].copy()
    base["D_hat"] = np.stack([p.D_hat.to_numpy(float) for p in preds]).mean(0)   # NaN propagates
    for col in ("failed", "non_positive_gap", "still_falling"):
        base[col] = np.stack([p[col].to_numpy(bool) for p in preds]).any(0)
    base["failure_reason"] = ["; ".join(sorted({p.failure_reason.iloc[i] for p in preds} - {""}))
                              for i in range(len(base))]
    for col in ("speed_rmse", "gap_rmse"):
        base[col] = np.stack([p[col].to_numpy(float) for p in preds]).mean(0)
    return base


def load_net(d: Path) -> BoundNet:
    z = np.load(d / "params.npz")
    variant = str(z["variant"])
    net = AccNet(variant, z["input_mean"], z["input_std"], np.float32)
    return BoundNet(net, {k: z[k].astype(np.float32) for k in ("W1", "b1", "W2", "b2", "W3", "b3")})


def build_systems(cfg: dict, root: Path, notes: list) -> dict:
    """{(config_id, seed): (label, SubhiSystem)}"""
    runs = {r["id"]: r for r in cfg["runs"]}
    systems = {}
    for r in cfg["runs"]:
        for s in r["seeds"]:
            nets, src, fb_used = {}, {}, []
            for c in TYPES:
                d = run_dir(root, r["id"], c, s)
                if is_complete(d):
                    nets[c], src[c] = load_net(d), r["id"]
                    continue
                fb = r.get("fallback_config")
                fd = run_dir(root, fb, c, s) if fb else None
                if fb and fb in runs and is_complete(fd):
                    nets[c], src[c] = load_net(fd), fb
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
            systems[(r["id"], s)] = (label, SubhiSystem(nets))
    return systems


def subhi_systems(seeds, notes: list) -> dict:
    out = {}
    for s in seeds:
        try:
            nets = {c: MonotoneNet(load_pt(CKPT_DIR / f"{c}_seed_{s}.pt")["model_state_dict"]) for c in TYPES}
        except FileNotFoundError:
            notes.append(f"Subhi checkpoint seed {s} not found; comparisons for that seed skipped")
            continue
        out[s] = SubhiSystem(nets)
    return out


def md_table(df: pd.DataFrame, cols, fmt=None) -> str:
    fmt = fmt or {}
    L = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else fmt.get(c, "{:.3f}").format(v))
            else:
                cells.append("" if v is None else str(v))
        L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage1/ablation.toml")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-paired", type=int, default=1000)
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out)
    cfg = load_config(a.config)
    notes: list = []
    pairs = pd.read_parquet(s1_data.PAIRS)
    events = pd.read_parquet(s1_data.EVENTS).reset_index(drop=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    meta = events[["event_id", "pair_id", "controller_type", "D", "scored", "split"]]

    systems = build_systems(cfg, out, notes)
    seeds_all = sorted({s for (_, s) in systems})
    sub = subhi_systems(sorted(set(seeds_all) | {0, 1, 2, 3, 4}), notes)

    preds = {}                                   # (config_id, seed) -> pred frame ; seed None = ensemble
    labels = {}
    for s, sysm in sub.items():
        preds[(SUBHI, s)] = _norm(replay_events(sysm, pairs, events))
        labels[(SUBHI, s)] = "Subhi monotone checkpoint (canonical replay)"
    for (cid, s), (label, sysm) in systems.items():
        preds[(cid, s)] = _norm(replay_events(sysm, pairs, events))
        labels[(cid, s)] = label
    cfg_ids = [r["id"] for r in cfg["runs"] if any(k[0] == r["id"] for k in systems)]
    seeds_of = {cid: sorted(s for (c, s) in systems if c == cid) for cid in cfg_ids}
    # ensembles; the Subhi ensemble is built per seed set so that comparisons use identical seeds
    ens = {}
    for cid in cfg_ids:
        ens[(cid, "ens")] = ensemble([preds[(cid, s)] for s in seeds_of[cid]])
        labels[(cid, "ens")] = f"{labels[(cid, seeds_of[cid][0])].split(' (')[0]} seed-mean ensemble (n={len(seeds_of[cid])})"
        have = [s for s in seeds_of[cid] if (SUBHI, s) in preds]
        if have:
            ens[(SUBHI, "ens", cid)] = ensemble([preds[(SUBHI, s)] for s in have])
    sub_all = [s for s in sorted(sub)]
    if sub_all:
        ens[(SUBHI, "ens")] = ensemble([preds[(SUBHI, s)] for s in sub_all])
        labels[(SUBHI, "ens")] = f"Subhi monotone seed-mean ensemble (n={len(sub_all)})"
    for k, p in {**preds, **{kk: v for kk, v in ens.items() if len(kk) == 2}}.items():
        name = f"{k[0]}_seed{k[1]}" if k[1] != "ens" else f"{k[0]}_ensemble"
        meta.merge(p, on=KEY, how="left", validate="one_to_one").to_csv(out / "predictions" / f"{name}.csv", index=False)

    # ------------------------------------------------------------------ scores
    rows = []
    sets = {name: events[events.split.isin(sp)] for name, sp in SPLITS.items()}
    for k, p in {**preds, **{kk: v for kk, v in ens.items() if len(kk) == 2}}.items():
        for sname, ev in sets.items():
            sp = p.merge(ev[KEY], on=KEY, how="inner")
            extra = {"config_id": k[0], "seed": "ensemble" if k[1] == "ens" else k[1], "split": sname}
            for r in cp.table_rows(labels[k], sp, ev, a.n_boot, extra):
                rows.append(r)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    # ------------------------------------------------------------------ paired bootstraps
    cf, cfinfo = None, {"status": "BLOCKED"}
    try:
        from phantomjam.stage0 import comparators as cm
        cf, cfinfo = cm.load_cf_baseline(sets["test"])
    except Exception as exc:                          # missing file is the normal case
        notes.append(f"cf baseline not loaded: {exc}")
    paired = []

    def pb(model_key, comp_key, a_df, b_df, split, comp_label):
        ev = sets[split]
        ent = {"model": labels.get(model_key, str(model_key)), "model_config": model_key[0],
               "seed": "ensemble" if model_key[1] == "ens" else model_key[1], "comparator": comp_label, "split": split}
        try:
            req = cp.required_events(ev)[KEY]       # strict_join rejects keys outside the required set
            fa = a_df.merge(req, on=KEY, how="inner")
            fb = b_df.merge(req, on=KEY, how="inner")
            res = cp.paired_bootstrap(ev, fa, fb, ent["model"], comp_label, n_boot=a.n_boot_paired)
            ent.update(groups=res["groups"], n_boot=res["n_boot"], bootstrap_seed=res["seed"])   # do not clobber `seed`
            ent["status"] = "ok"
        except cp.PairedKeyError as exc:
            ent.update(status="UNAVAILABLE", reason=str(exc))
        paired.append(ent)

    uroll = "U-roll" if "U-roll" in cfg_ids else None
    for cid in cfg_ids:
        for sk in seeds_of[cid] + ["ens"]:
            mk = (cid, sk)
            ma = preds[mk] if sk != "ens" else ens[mk]
            for split in ("dev", "test"):
                # vs Subhi monotone (same seed / same seed set)
                if sk != "ens" and (SUBHI, sk) in preds:
                    pb(mk, None, ma, preds[(SUBHI, sk)], split, f"{SUBHI} seed{sk}")
                elif sk == "ens" and (SUBHI, "ens", cid) in ens:
                    pb(mk, None, ma, ens[(SUBHI, "ens", cid)], split, f"{SUBHI} ensemble (same seeds)")
                # vs U-roll (same seed / ensemble)
                if uroll and cid != uroll:
                    ub = (uroll, sk)
                    if sk == "ens" and ub in ens:
                        pb(mk, None, ma, ens[ub], split, "U-roll ensemble")
                    elif sk != "ens" and ub in preds:
                        pb(mk, None, ma, preds[ub], split, f"U-roll seed{sk}")
            if cf is not None:
                pb(mk, None, ma, _norm(cf), "test", "cf_stability_mlp_unconstrained (supplied)")
    if cf is None:
        notes.append(f"cf baseline comparison BLOCKED: {cfinfo.get('needed_file', 'Inputs/cf_baseline_predictions.json')} "
                     "not present")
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
    L = ["# Stage 1 summary", "",
         f"Config: `{a.config}`. Canonical numpy replay (events_v4), Stage-0 score function, n_boot={a.n_boot} "
         f"(CIs) / {a.n_boot_paired} (paired). Splits: train, val, dev = train+val pooled (model-selection score), test (all reported).",
         "dev/train/val events are in-sample for the acceleration objective; the closed-loop D is not a training target.", ""]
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
        sel = pdf[pdf.group == "overall"]
        L += [md_table(sel, ["model_config", "seed", "comparator", "split", "n_pairs", "spearman_diff", "spearman_diff_lo",
                             "spearman_diff_hi", "mae_diff", "mae_diff_lo", "mae_diff_hi"],
                       {"mae_diff": "{:+.4f}", "mae_diff_lo": "{:+.4f}", "mae_diff_hi": "{:+.4f}"}), ""]
    L += ["Per-controller paired results: `paired_summary.csv`, `paired_bootstrap.json`. Per-pair predictions: `predictions/`.", ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print(f"evaluate done in {time.time() - t0:.0f}s: {len(summary)} score rows, {len(paired)} paired comparisons; "
          f"notes={len(notes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
