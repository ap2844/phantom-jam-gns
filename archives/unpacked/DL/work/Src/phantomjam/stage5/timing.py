"""python -m phantomjam.stage5.timing [--id ID ...] [--controller human] [--steps 300] [--replay]
-> Results/stage5/timing.json.  One training epoch (steps + validation), single process, 1 BLAS thread.
--replay additionally times persistent vs window_reset replay (BoundRNN) of random-parameter gru/lstm nets."""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from phantomjam.stage5 import registry  # noqa: E402


def replay_timing(cell, n=236, steps=300, H=64, L=30):
    from phantomjam.stage5.rnn import FastRNNModel
    mean, std = np.array([20., 0., 15.]), np.array([8., 1.5, 6.])
    rng = np.random.default_rng(0)
    out = {}
    for mode in ("persistent", "window_reset"):
        m = FastRNNModel(cell, mean, std, np.float32, L=L, hidden=H, rnn_mode=mode)
        b = m.bound(m.init_params(0))
        pre = {"hist": np.stack([rng.normal(20, 5, (n, L - 1)), rng.normal(0, 1, (n, L - 1)), rng.normal(15, 4, (n, L - 1))], -1).astype(np.float32)}
        st = b.init_state(pre)
        x = np.stack([rng.normal(20, 5, n), rng.normal(0, 1, n), rng.normal(15, 4, n)], -1).astype(np.float32)
        t0 = time.perf_counter()
        for _ in range(steps):
            _, st = b.step(st, x)
        out[mode] = {"seconds_per_step_all_events": (time.perf_counter() - t0) / steps, "n_events": n, "steps": steps}
    out["window_reset_over_persistent"] = out["window_reset"]["seconds_per_step_all_events"] / out["persistent"]["seconds_per_step_all_events"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage5/candidates.toml")
    ap.add_argument("--id", action="append")
    ap.add_argument("--controller", default="human")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args(argv)
    registry.install()
    from phantomjam.stage1 import data as D
    from phantomjam.stage2 import train as T
    cfg = registry.load_config5(a.config)
    arr = D.load_arrays()[a.controller]
    res = {}
    for r in cfg["runs"]:
        if a.id and r["id"] not in a.id:
            continue
        t0 = time.perf_counter()
        out = T.train_one(arr, {**r, "max_epochs": 1, "steps_per_epoch": a.steps}, 0)
        res[r["id"]] = {"epoch_seconds": out["history"][0]["seconds"], "total_seconds": time.perf_counter() - t0,
                        "steps": a.steps, "controller": a.controller, "val_total": out["history"][0]["val_total"],
                        "n_params": int(sum(v.size for v in out["params"].values())),
                        "note": "measured while other jobs were running" }
        print(r["id"], res[r["id"]], flush=True)
    if a.replay:
        for cell in ("gru", "lstm"):
            res[f"replay_{cell}"] = replay_timing(cell)
            print(f"replay_{cell}", res[f"replay_{cell}"], flush=True)
    registry.OUT.mkdir(parents=True, exist_ok=True)
    p = registry.OUT / "timing.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(res)
    p.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
