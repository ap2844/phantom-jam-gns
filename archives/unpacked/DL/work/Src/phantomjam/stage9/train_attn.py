"""WSL GPU: T-attn30 (vehicle embedding) / T-attn30-novehicle; 5 seeds x 3 controller types trained as one batched ensemble.
python -m phantomjam.stage9.train_attn --variant vehicle|novehicle --out Results/stage9"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phantomjam.stage8 import torch_train as tt
from phantomjam.stage9 import engine as E

TYPES = tt.CONTROLLER_TYPES


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["vehicle", "novehicle"], default="vehicle")
    ap.add_argument("--pairs", default="Data/processed/astazero/pairs.parquet")
    ap.add_argument("--out", default="Results/stage9")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--types", nargs="+", default=list(TYPES))
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--segs", type=int, default=64)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--tag", default=None, help="config id override (e.g. for lr trials)")
    a = ap.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    cid = a.tag or ("T-attn30" if a.variant == "vehicle" else "T-attn30-novehicle")
    L = 30
    ds = tt.build_datasets(pd.read_parquet(a.pairs))
    cfg = dict(tt.UROLL)
    cfg["lr"] = a.lr
    cfg["batch_size"], cfg["rollout_segments"], cfg["patience"] = a.batch, a.segs, a.patience
    if a.max_epochs:
        cfg["max_epochs"] = a.max_epochs
    if a.steps:
        cfg["steps_per_epoch"] = a.steps
    log = lambda s: print(s, flush=True)
    model = E.TransformerEns(L=L, vehicle=(a.variant == "vehicle"))
    log(f"{cid}: n_params per net = {model.n_params()}")
    slots = [E.SlotData(c, ds[c].train, ds[c].validation, ds[c].input_mean, ds[c].input_std, L=L) for c in a.types]
    for s in slots:
        log(f"  slot {s.name}: valid acc rows {len(s.valid_tr)}/{s.train_rows}, chunks {len(s.chunks)}, val segs {len(s.seg_v)}")
    pool = E.Pool(slots, dev, L=L)
    slot_of, names, init_seeds = [], [], []
    for s in a.seeds:
        for ci, c in enumerate(a.types):
            slot_of.append(ci); names.append((c, s)); init_seeds.append(s * 10 + ci + 7)
    ens = E.Ensemble(pool, model, slot_of, {**cfg, "sample_seed": 3000 + a.seeds[0]}, init_seeds, log=log, graph=False)
    res = ens.run()
    out = Path(a.out)
    for m, (c, s) in enumerate(names):
        info = {"epochs_run": int(res["epochs_run"][m]), "best_epoch": int(res["best_epoch"][m]),
                "best_val_loss": float(res["best_val"][m]), "stopped_early": bool(res["stopped_early"][m]),
                "wall_time_s": res["wall"], "wall_note": "shared batched run"}
        meta = {"config_id": cid, "controller": c, "vehicle": None, "seed": s, "config": cfg, "init_seed": init_seeds[m],
                "model": "transformer", "L": L}
        E.write_run(out / "runs" / cid / f"{c}_seed{s}", model.export(res["P"], m), slots[a.types.index(c)], res["history"][m],
                    info, meta)
    log(f"{cid} done in {res['wall'] / 60:.1f} min")
    (out / f"DONE_{cid}.txt").write_text("done\n")


if __name__ == "__main__":
    main()


