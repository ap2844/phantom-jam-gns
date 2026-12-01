"""Near-equilibrium mask and gap-band sparsity on synthetic pairs."""
import numpy as np
import pandas as pd

from phantomjam.stats import gap_band, near_equilibrium_mask, speed_bin


def pairs(v, dv, a, chunk="c0"):
    n = len(v)
    return pd.DataFrame({"chunk_id": chunk, "t": 0.1 * np.arange(n), "v": v, "dv": dv, "a": a,
                         "gap": 20.0 + np.zeros(n), "controller_type": "ACC-min"})


def test_near_equilibrium_requires_hold_and_speed():
    n = 100
    p = pairs(np.full(n, 20.0), np.zeros(n), np.zeros(n))
    assert near_equilibrium_mask(p, 0.5, 0.2, 50, v_min=2.0).all()
    p.loc[40, "dv"] = 1.0  # breaks the run into 40 + 59 samples: only the second holds 5 s
    m = near_equilibrium_mask(p, 0.5, 0.2, 50, v_min=2.0)
    assert not m[:41].any() and m[41:].all()
    standstill = pairs(np.zeros(n), np.zeros(n), np.zeros(n))
    assert not near_equilibrium_mask(standstill, 0.5, 0.2, 50, v_min=2.0).any()
    assert near_equilibrium_mask(standstill, 0.5, 0.2, 50, v_min=0.0).all()


def test_sparse_bins_flagged():
    v = np.concatenate([np.full(700, 19.0), np.full(100, 5.0)])
    p = pairs(v, np.zeros(800), np.zeros(800))
    b = speed_bin(p["v"], 2.0, 36.0)
    g = gap_band(p, b, [0.05, 0.95], 600)
    assert g["overall"]["18-20"]["sparse"] is False
    assert g["overall"]["4-6"]["sparse"] is True
