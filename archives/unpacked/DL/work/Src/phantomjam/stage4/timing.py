"""python -m phantomjam.stage4.timing  -> Results/stage4/timing.json (single process, 1 BLAS thread).

(1) one ACC-min epoch (300 steps + validation) of U-roll-D1 vs U-roll (lambda_D = 0, no event loss);
(2) one full event-loss forward+backward per controller over ALL its training events (float32, untrained net);
(3) softmin bias diagnostics with the Stage-1 U-roll seed-0 nets: soft (tau) vs hard-min D_hat on train events.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from phantomjam.stage1 import data as D  # noqa: E402
from phantomjam.stage1.evaluate import load_net  # noqa: E402
from phantomjam.stage1.nets import AccNet  # noqa: E402
from phantomjam.stage4 import event_loss as EL  # noqa: E402
from phantomjam.stage4 import folds as F  # noqa: E402
from phantomjam.stage4 import train as T  # noqa: E402

WORK = Path(__file__).resolve().parents[3]


def main():
    pairs, events, _ = F.load_inputs()
    arrs = D.load_arrays(pairs)
    res = {"note": "single process; measured while a 16-process Stage-2 sweep was running (inflated)"}
    batches = {}
    for c in ("human", "ACC-min", "ACC-max"):
        ev = events[events.controller_type == c]
        batches[c] = (EL.build_event_batch(pairs, ev[ev.split == "train"], c), EL.build_event_batch(pairs, ev[ev.split == "val"], c))
    res["event_counts"] = {c: {"train_pairs": len(b[0]), "val_pairs": len(b[1]), "max_steps": int(b[0].XL.shape[0] - 1),
                               "excluded": b[0].excluded} for c, b in batches.items()}
    arr = arrs["ACC-min"]
    tr, va = batches["ACC-min"]
    base = {"id": "t", "weights": "unconstrained", "rollout_weight": 1.0, "max_epochs": 1, "patience": 1}
    for name, lam in (("U-roll-D1", 1.0), ("U-roll", 0.0)):
        t0 = time.perf_counter()
        r = T.train_one(arr, {**base, "lambda_D": lam}, 0, events=tr if lam else None, val_events=va)
        res[f"acc_min_epoch_seconds_{name}"] = time.perf_counter() - t0
    res["event_forward_backward_seconds"] = {}
    for c, (b, _) in batches.items():
        net = AccNet("unconstrained", arrs[c].mean, arrs[c].std, np.float32)
        p = net.init_params(0)
        eff = net.effective(p)
        g = net.zeros_like_params()
        t0 = time.perf_counter()
        o = EL.event_loss(net, eff, b, 0.05, g, 1.0)
        res["event_forward_backward_seconds"][c] = {"seconds": time.perf_counter() - t0, "n_pairs": len(b), "n_clamped": o["n_clamped"]}
        t0 = time.perf_counter()
        EL.event_loss(net, eff, b, 0.05)
        res["event_forward_backward_seconds"][c]["forward_only_seconds"] = time.perf_counter() - t0
    bias = {}
    s1 = WORK / "Results" / "stage1" / "runs" / "U-roll"
    for c, (b, _) in batches.items():
        d = s1 / f"{c}_seed0"
        if not (d / "manifest.json").exists():
            continue
        bn = load_net(d)
        o = EL.event_loss(bn.net, bn.eff, b, 0.05, detail=True)
        h = EL.event_loss(bn.net, bn.eff, b, 0.0, detail=True)
        bias[c] = {"loss_tau0.05": o["loss"], "loss_hard": h["loss"], "n_clamped": o["n_clamped"],
                   "mean_Dhat_soft_minus_hard": float(np.mean(o["D_hat_soft"] - h["D_hat_soft"])),
                   "max_abs_Dhat_soft_minus_hard": float(np.max(np.abs(o["D_hat_soft"] - h["D_hat_soft"]))),
                   "mean_D_target": float(np.mean(b.D)), "mean_Dhat_hard": float(np.mean(h["D_hat_soft"]))}
    res["tau_bias_stage1_U-roll_seed0_train_events"] = bias
    out = WORK / "Results" / "stage4" / "timing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
