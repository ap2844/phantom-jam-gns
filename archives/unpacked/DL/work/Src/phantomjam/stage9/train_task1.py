"""WSL GPU: U-roll-T (5 seeds x 3 types, one batched ensemble) then V-ft-T (5 x 3 x 4 vehicles, one batched ensemble).
python -m phantomjam.stage9.train_task1 --out Results/stage9 [--seeds 0 1 2 3 4] [--max-epochs N --steps N (smoke)]
Export layout = stage8 (runs/<config>/<name>/params.npz, history.csv, manifest.json)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phantomjam.stage8 import torch_train as tt
from phantomjam.stage9 import engine as E

TYPES = tt.CONTROLLER_TYPES


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="Data/processed/astazero/pairs.parquet")
    ap.add_argument("--out", default="Results/stage9")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--stages", nargs="+", default=["uroll", "vft"])
    a = ap.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    out = Path(a.out)
    pairs = pd.read_parquet(a.pairs)
    ds = tt.build_datasets(pairs)
    log = lambda s: print(s, flush=True)
    seeds = a.seeds
    ucfg, vcfg = dict(tt.UROLL), dict(tt.VFT)
    for c in (ucfg, vcfg):
        if a.max_epochs:
            c["max_epochs"] = a.max_epochs
        if a.steps:
            c["steps_per_epoch"] = a.steps
    model = E.MLPEns()
    # ------------------------------------------------------------ U-roll-T
    tslots = [E.SlotData(c, ds[c].train, ds[c].validation, ds[c].input_mean, ds[c].input_std) for c in TYPES]
    if "uroll" in a.stages:
        pool = E.Pool(tslots, dev)
        slot_of, names, init_seeds = [], [], []
        for s in seeds:
            for ci, c in enumerate(TYPES):
                slot_of.append(ci); names.append((c, s)); init_seeds.append(s * 10 + ci)
        log(f"U-roll-T: {len(names)} models in one ensemble")
        ens = E.Ensemble(pool, model, slot_of, {**ucfg, "sample_seed": 1000 + seeds[0]}, init_seeds, include_init=False, log=log,
                         graph=not a.no_graph)
        res = ens.run()
        for m, (c, s) in enumerate(names):
            info = {"epochs_run": int(res["epochs_run"][m]), "best_epoch": int(res["best_epoch"][m]),
                    "best_val_loss": float(res["best_val"][m]), "stopped_early": bool(res["stopped_early"][m]),
                    "wall_time_s": res["wall"], "wall_note": "shared batched run (all models trained simultaneously)"}
            meta = {"config_id": "U-roll-T", "controller": c, "vehicle": None, "seed": s, "config": ucfg,
                    "init_seed": init_seeds[m], "batched_models": len(names)}
            E.write_run(out / "runs" / "U-roll-T" / f"{c}_seed{s}", model.export(res["P"], m), tslots[TYPES.index(c)],
                        res["history"][m], info, meta)
        log(f"U-roll-T done in {res['wall'] / 60:.1f} min")
        del ens, pool
        torch.cuda.empty_cache()
    # ------------------------------------------------------------ V-ft-T
    if "vft" in a.stages:
        vslots, vkeys = [], []
        for c in TYPES:
            d = ds[c]
            for v in E.VEHICLES:
                tr = d.train[d.train["follower_vehicle"].astype(str) == v]
                va = d.validation[d.validation["follower_vehicle"].astype(str) == v]
                vslots.append(E.SlotData(f"{c}/{tt.VEH_SHORT[v]}", tr, va, d.input_mean, d.input_std))
                vkeys.append((c, v))
        pool = E.Pool(vslots, dev)
        slot_of, names, plist = [], [], []
        for s in seeds:
            for si, (c, v) in enumerate(vkeys):
                z = np.load(out / "runs" / "U-roll-T" / f"{c}_seed{s}" / "params.npz")
                assert np.allclose(z["input_mean"], ds[c].input_mean) and np.allclose(z["input_std"], ds[c].input_std)
                plist.append({k: z[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3")})
                slot_of.append(si); names.append((c, v, s))
        P0 = model.from_numpy(plist)
        log(f"V-ft-T: {len(names)} models in one ensemble")
        ens = E.Ensemble(pool, model, slot_of, {**vcfg, "sample_seed": 2000 + seeds[0]}, [0] * len(names), P0=P0,
                         include_init=True, log=log, graph=not a.no_graph)
        res = ens.run()
        for m, (c, v, s) in enumerate(names):
            info = {"epochs_run": int(res["epochs_run"][m]), "best_epoch": int(res["best_epoch"][m]),
                    "best_val_loss": float(res["best_val"][m]), "stopped_early": bool(res["stopped_early"][m]),
                    "wall_time_s": res["wall"], "wall_note": "shared batched run (all models trained simultaneously)"}
            meta = {"config_id": "V-ft-T", "controller": c, "vehicle": v, "seed": s, "config": vcfg,
                    "parent": f"runs/U-roll-T/{c}_seed{s}"}
            E.write_run(out / "runs" / "V-ft-T" / f"{c}_{tt.VEH_SHORT[v]}_seed{s}", model.export(res["P"], m),
                        vslots[vkeys.index((c, v))], res["history"][m], info, meta)
        log(f"V-ft-T done in {res['wall'] / 60:.1f} min")
    (out / "TRAIN_TASK1_DONE.txt").write_text("done\n")


if __name__ == "__main__":
    main()
