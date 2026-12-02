"""python -m phantomjam.stage3.timing [--id U-gru36] [--controller human] [--steps 300] -> Results/stage3/timing.json
One training epoch (steps_per_epoch steps + validation), single process, 1 BLAS thread."""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

from phantomjam.stage3 import registry  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage3/candidates.toml")
    ap.add_argument("--id", action="append")
    ap.add_argument("--controller", default="human")
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args(argv)
    registry.install()
    from phantomjam.stage1 import data as D
    from phantomjam.stage2 import train as T
    cfg = registry.load_config3(a.config)
    arr = D.load_arrays()[a.controller]
    res = {}
    for r in cfg["runs"]:
        if a.id and r["id"] not in a.id:
            continue
        t0 = time.perf_counter()
        out = T.train_one(arr, {**r, "max_epochs": 1, "steps_per_epoch": a.steps}, 0)
        res[r["id"]] = {"epoch_seconds": out["history"][0]["seconds"], "total_seconds": time.perf_counter() - t0,
                        "steps": a.steps, "controller": a.controller, "val_total": out["history"][0]["val_total"],
                        "n_params": int(sum(v.size for v in out["params"].values()))}
        print(r["id"], res[r["id"]], flush=True)
    registry.OUT.mkdir(parents=True, exist_ok=True)
    p = registry.OUT / "timing.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(res)
    p.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
