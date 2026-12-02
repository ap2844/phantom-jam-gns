"""python -m phantomjam.stage6.timing [--controller human] [--out Results/stage6/timing.json]

Single process, 1 BLAS thread: wall seconds of ONE full epoch (300 steps + validation) per config on the chosen controller
(default human). V-roll / V-ft are reported per vehicle net (a type needs 4 of them: x4 per epoch-equivalent)."""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from phantomjam.stage1 import data as D  # noqa: E402
from phantomjam.stage6 import train as T  # noqa: E402
from phantomjam.stage6.common import VEHICLES  # noqa: E402
from phantomjam.stage6.sweep import OUT, S1_OUT, load_config, parent_dir  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="Configs/stage6/candidates.toml")
    ap.add_argument("--controller", default="human")
    ap.add_argument("--out", default=str(OUT / "timing.json"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    arr = D.load_arrays()[a.controller]
    res = {"note": "single process, 1 BLAS thread, 300 steps + validation; measured while the Stage-5 pipeline may be running (inflated)",
           "controller": a.controller, "seconds_per_epoch": {}}
    for r in cfg["runs"]:
        e = {**r, "max_epochs": 1, "patience": 1}
        t0 = time.perf_counter()
        out, _, _ = T.fit_slot(e, a.controller, None if r["model"] == "v-emb" else VEHICLES[0], 0, arr,
                               parent_dir=parent_dir(r, a.controller, 0, S1_OUT) if r["model"] == "v-ft" else None)
        wall = time.perf_counter() - t0
        ep = out["history"][-1]["seconds"]
        res["seconds_per_epoch"][r["id"]] = {"epoch_seconds": ep, "fit_wall_incl_setup": wall,
                                            "per": "controller net" if r["model"] == "v-emb" else f"vehicle net ({VEHICLES[0]}); x4 per type",
                                            "n_params_per_net": sum(v.size for v in out["params"].values())}
        print(r["id"], f"{ep:.2f} s/epoch")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
