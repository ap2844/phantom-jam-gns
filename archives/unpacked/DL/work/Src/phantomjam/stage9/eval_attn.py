"""Windows numpy: stateful canonical replay (stage2.replay_state, unchanged) of the exported transformers / torch-trained systems.
python -m phantomjam.stage9.eval_attn --configs T-attn30 T-attn30-novehicle [--out Results/stage9]
Decision rule (pre-registered): advance iff dev ensemble pooled Spearman >= V-ft dev ensemble + .02 AND paired CI lower bound > -.01."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import phantomjam.stage0  # noqa: F401
from phantomjam.stage0 import compare as cp
from phantomjam.stage0.common import TYPES, jsonable
from phantomjam.stage1.evaluate import KEY, SPLITS, _norm, ensemble, md_table
from phantomjam.stage2.evaluate import load_stage1_preds
from phantomjam.stage2.replay_state import StatefulSystem, build_prehistory, replay_events_stateful
from phantomjam.stage4 import folds as F
from phantomjam.stage9.attn_np import BoundAttn, NpTransformer

WORK = Path(__file__).resolve().parents[3]
VEHICLES = ("Audi(A6)", "BMW(X5)", "Mercedes(AClass)", "Tesla(Model3)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "Results" / "stage9"))
    ap.add_argument("--configs", nargs="+", default=["T-attn30", "T-attn30-novehicle"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--tag", default="attn")
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out)
    pairs, events, _ = F.load_inputs()
    events = events.reset_index(drop=True)
    meta = events[["event_id", "pair_id", "controller_type", "follower_vehicle", "D", "scored", "split"]]
    sets = {n: events[events.split.isin(sp)] for n, sp in SPLITS.items()}
    pre = build_prehistory(pairs, events, 30)
    pre["veh"] = events["follower_vehicle"].astype(str).map({v: i for i, v in enumerate(VEHICLES)}).fillna(0).astype(int).to_numpy()
    (out / "predictions").mkdir(exist_ok=True)
    preds, labels, notes = {}, {}, []
    for cid in a.configs:
        got = []
        for s in a.seeds:
            nets = {}
            for c in TYPES:
                d = out / "runs" / cid / f"{c}_seed{s}"
                if not (d / "manifest.json").exists():
                    break
                nets[c] = BoundAttn(NpTransformer(np.load(d / "params.npz")))
            if len(nets) < 3:
                notes.append(f"SKIPPED {cid} seed {s}: incomplete")
                continue
            ts = time.time()
            preds[(cid, s)] = _norm(replay_events_stateful(StatefulSystem(nets), pairs, events, prehistory=pre))
            labels[(cid, s)] = cid
            got.append(s)
            print(f"{cid} seed {s} replayed in {time.time() - ts:.0f}s", flush=True)
        if got:
            preds[(cid, "ens")] = ensemble([preds[(cid, s)] for s in got])
            labels[(cid, "ens")] = f"{cid} seed-mean ensemble (n={len(got)})"
    ref = {}
    for nm, d in (("U-roll", WORK / "Results" / "stage1"), ("V-ft", WORK / "Results" / "stage6")):
        for s in a.seeds + ["ens"]:
            p = load_stage1_preds(d, nm, s)
            if p is not None:
                ref[(nm, s)] = p
                labels[(nm, s)] = f"{nm} (numpy)" + (" ensemble" if s == "ens" else "")
    allp = {**preds, **ref}
    for k, p in preds.items():
        nm = f"{k[0]}_seed{k[1]}" if k[1] != "ens" else f"{k[0]}_ensemble"
        meta.merge(p, on=KEY, how="left").to_csv(out / "predictions" / f"{nm}.csv", index=False)
    rows = []
    for k, p in allp.items():
        for sname, ev in sets.items():
            extra = {"config_id": k[0], "seed": "ensemble" if k[1] == "ens" else k[1], "split": sname}
            rows.extend(cp.table_rows(labels[k], p.merge(ev[KEY], on=KEY, how="inner"), ev, a.n_boot, extra))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / f"summary_{a.tag}.csv", index=False)
    cf = None
    try:
        from phantomjam.stage0 import comparators as cm
        cf, _ = cm.load_cf_baseline(sets["test"])
    except Exception as exc:
        notes.append(f"cf baseline not loaded: {exc}")
    paired = []

    def pb(mk, a_df, b_df, split, comp):
        ent = {"model_config": mk[0], "seed": "ensemble" if mk[1] == "ens" else mk[1], "comparator": comp, "split": split}
        try:
            req = cp.required_events(sets[split])[KEY]
            res = cp.paired_bootstrap(sets[split], a_df.merge(req, on=KEY), b_df.merge(req, on=KEY), labels[mk], comp, n_boot=a.n_boot)
            ent.update(groups=res["groups"], status="ok")
        except cp.PairedKeyError as exc:
            ent.update(status="UNAVAILABLE", reason=str(exc))
        paired.append(ent)

    for cid in a.configs:
        for sk in a.seeds + ["ens"]:
            if (cid, sk) not in preds:
                continue
            for split in ("dev", "test"):
                for nm in ("V-ft", "U-roll"):
                    if (nm, sk) in ref:
                        pb((cid, sk), preds[(cid, sk)], ref[(nm, sk)], split, f"{nm} (numpy) " + ("ensemble" if sk == "ens" else f"seed{sk}"))
            if cf is not None:
                pb((cid, sk), preds[(cid, sk)], _norm(cf), "test", "cf_stability_mlp (supplied)")
    prow = []
    for e in paired:
        for g, r in (e.get("groups") or {}).items():
            prow.append({"model_config": e["model_config"], "seed": e["seed"], "comparator": e["comparator"], "split": e["split"],
                         "group": g, "n_pairs": r["n_pairs"], "spearman_model": r["spearman_a"], "spearman_comp": r["spearman_b"],
                         "spearman_diff": r["spearman_diff"], "spearman_diff_lo": r["spearman_diff_lo"],
                         "spearman_diff_hi": r["spearman_diff_hi"], "mae_diff": r["mae_diff"], "mae_diff_lo": r["mae_diff_lo"],
                         "mae_diff_hi": r["mae_diff_hi"]})
    pdf = pd.DataFrame(prow)
    pdf.to_csv(out / f"paired_{a.tag}.csv", index=False)
    # decision rule
    dec = {}
    for cid in a.configs:
        e = pdf[(pdf.model_config == cid) & (pdf.seed.astype(str) == "ensemble") & (pdf.group == "overall") & (pdf.split == "dev")
                & (pdf.comparator == "V-ft (numpy) ensemble")]
        if len(e):
            r = e.iloc[0]
            dec[cid] = {"dev_ens": float(r.spearman_model), "vft_dev_ens": float(r.spearman_comp), "diff": float(r.spearman_diff),
                        "ci_lo": float(r.spearman_diff_lo), "ci_hi": float(r.spearman_diff_hi),
                        "advance": bool(r.spearman_diff >= 0.02 and r.spearman_diff_lo > -0.01)}
    (out / f"decision_{a.tag}.json").write_text(json.dumps(dec, indent=1), encoding="utf-8")
    ok = summary[summary.score_status.astype(str).eq("available")]
    L = [f"# Stage 9 {a.tag} evaluation", ""] + [f"- {n}" for n in notes] + ["", "Decision (dev, vs V-ft numpy ensemble):", "", "```", json.dumps(dec, indent=1), "```", ""]
    for split in ("dev", "test"):
        per = ok[(ok.split == split) & (ok.group == "overall")]
        L += [f"## {split} overall", "", md_table(per, ["config_id", "seed", "spearman", "mae"], {"mae": "{:.4f}"}), ""]
    L += ["## Paired (overall)", "", md_table(pdf[pdf.group == "overall"][pdf.seed.astype(str).eq("ensemble")],
          ["model_config", "comparator", "split", "spearman_model", "spearman_comp", "spearman_diff", "spearman_diff_lo",
           "spearman_diff_hi", "mae_diff", "mae_diff_lo", "mae_diff_hi"], {"mae_diff": "{:.4f}", "mae_diff_lo": "{:.4f}", "mae_diff_hi": "{:.4f}"}) if len(pdf) else ""]
    (out / f"EVAL_{a.tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"done {time.time() - t0:.0f}s", json.dumps(dec))


if __name__ == "__main__":
    main()
