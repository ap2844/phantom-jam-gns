"""H1 hybrid (pre-declared 2026-12-01 by Opus BEFORE computing): V-ft predictions for ACC-min/ACC-max, U-roll for human.
Motivation: V-ft CV-dev human .515 vs U-roll .758 (overfit of per-vehicle human nets across runs).
Rule: H1 replaces V-ft as headline iff CV-dev pooled diff (H1 - V-ft) CI lo > 0 AND dev-ens pooled diff CI lo > -.02
AND collisions (5 seeds, dev+test) <= V-ft. Test reported, never used to decide. No training: composition of stored predictions.
Run: cd work; $env:PYTHONPATH='Src'; ..\\.venv\\Scripts\\python.exe scripts_hybrid_h1.py
"""
import json
from pathlib import Path

import pandas as pd

from phantomjam.stage10 import summarize as S
from phantomjam.stage4 import folds as F

R = Path("Results")
vft = S.load_bundle("V-ft", R / "stage6/predictions", R / "stage6/cv/predictions", "V-ft")
ur = S.load_bundle("U-roll", R / "stage1/predictions", R / "stage4/cv/predictions", "U-roll")


def mix(da, db):
    o = {}
    for s in da:
        if s in db:
            a, b = da[s], db[s]
            o[s] = pd.concat([a[a.controller_type.astype(str) != "human"], b[b.controller_type.astype(str) == "human"]],
                             ignore_index=True)
    return o


h1 = S.Bundle("H1", mix(vft.full, ur.full), mix(vft.cv, ur.cv))
_, events, _ = F.load_inputs()
dev, test = events[events.split.isin(["train", "val"])], events[events.split == "test"]
out = {}
for nm, b in (("H1", h1), ("V-ft", vft)):
    out[nm] = {"dev": S.score(b.full["ens"], dev), "cv": S.score(b.cv["ens"], dev), "test": S.score(b.full["ens"], test),
               "coll": S.collisions(b, events[events.split.isin(["train", "val", "test"])])}
for split, ev, cv in (("dev", dev, False), ("cv", dev, True), ("test", test, False)):
    g = S.paired(ev, (h1.cv if cv else h1.full)["ens"], (vft.cv if cv else vft.full)["ens"], 1000)
    out[f"paired_{split}"] = {k: {kk: v[kk] for kk in v if "spearman" in kk or "mae" in kk} for k, v in (g or {}).items()}
Path("Results/stage10/H1_hybrid.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=lambda x: round(float(x), 4)))
