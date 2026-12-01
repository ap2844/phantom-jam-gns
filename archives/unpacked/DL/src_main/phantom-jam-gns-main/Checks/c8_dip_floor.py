"""c8: direct-leader dip floor for pre-registration amendment 2 (A6).

The same method as c6, part 1 (its d_noise_range, imported unchanged): a recovering cosine dip of
depth d (20 s long) is given to leader and follower with no amplification (true D = 1). White speed
noise of SD sd is added to each car independently. Depth = mean of the 5 s before the dip minus the
minimum speed. 20000 draws, seed 0. Prints the 95% range of D for small dips.

Rule fixed before running (amendment 2, A6): the floor is the smallest listed dip whose 95% range
at 2 cm/s stays within 1 +/- 0.05, the dead band of the primary label.

Synthetic only. Touches no openACC data, event, D or label.
Run from inside Checks/:  python c8_dip_floor.py [--out ../Results/events_v3/floor_check.md]

Amendment 3 (A10): --datasets reruns the same check at each external dataset's measured speed noise
and sampling rate (Results/stats/<name>/noise.json, "noise_mps" per sampling step; leader speeds
only, no event, D or label), over a wider dip grid. 0.1 s data use c6's d_noise_range unchanged; 1 s
data get their noise at the 1 s instants only and are linearly interpolated to 0.1 s, as
phantomjam.load_external converts them. The dataset's floor is the smallest dip of DIPS_EXT whose
95% range stays within 1 +/- 0.05 (worst sampling step of the dataset). A dataset is excluded if
fewer than MIN_EVENTS of its platoon-leader slowdowns that pass event rule v2 (leader speed only)
have a leader depth at or above that floor ("almost no leader dip clears it"; 5 = the small-type
rule's minimum number of events per class).
  python c8_dip_floor.py --datasets uga_ev cats_acc cats_platoon carma1 --out ../Results/events_v4/floor_check.md
"""
import argparse
import json
from pathlib import Path

import numpy as np

from c6_prereg_numbers import DT, d_noise_range

DIPS = (0.5, 0.75, 1.0, 1.5, 2.0)
SDS = (0.02, 0.05)
TOL = 0.05
DIPS_EXT = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)
MIN_EVENTS = 5


def d_noise_range_rate(depth, sd, raw_dt, n=20000, dur=20.0, seed=0):
    """c6's check with noise at the file's own sampling step, interpolated to 0.1 s."""
    if abs(raw_dt - DT) < 1e-9:
        return d_noise_range(depth, sd, n=n, dur=dur, seed=seed)
    rng = np.random.default_rng(seed)
    t = np.arange(0, 5 + dur + 10, DT)
    in_dip = (t >= 5) & (t < 5 + dur)
    v = 20.0 - np.where(in_dip, depth * 0.5 * (1 - np.cos(2 * np.pi * (t - 5) / dur)), 0.0)
    sub = int(round(raw_dt / DT))
    ks = np.arange(0, t.size, sub)

    def sampled():
        x = v[ks] + rng.normal(0, sd, (n, ks.size))
        return np.stack([np.interp(np.arange(ks[-1] + 1), ks, row) for row in x])

    def dip_depth(x):
        return x[:, :50].mean(axis=1) - x.min(axis=1)

    d = dip_depth(sampled()) / dip_depth(sampled())
    return np.percentile(d, [2.5, 97.5])


def dataset_rows(name):
    noise = json.loads(Path(f"../Results/stats/{name}/noise.json").read_text())["summary"]
    rows = []
    for step, g in noise["by_step"].items():
        sd = g["noise_mps"]
        for depth in DIPS_EXT:
            lo, hi = d_noise_range_rate(depth, sd, float(step), n=5000)
            rows.append({"dataset": name, "step": float(step), "sd": sd, "dip": depth,
                         "lo": float(lo), "hi": float(hi),
                         "within": bool(lo >= 1 - TOL and hi <= 1 + TOL)})
    ok_by_step = {}
    for r in rows:
        ok_by_step.setdefault(r["step"], []).append(r["dip"] if r["within"] else None)
    floors = [min([d for d in v if d is not None], default=None) for v in ok_by_step.values()]
    floor = None if any(f is None for f in floors) else max(floors)
    depths = noise["leader_depths_v2"]
    n_ok = sum(d >= floor for d in depths) if floor is not None else 0
    return rows, {"dataset": name, "floor": floor, "leader_slowdowns_v2": len(depths),
                  "at_or_above_floor": n_ok, "excluded": n_ok < MIN_EVENTS}


def datasets_markdown(names):
    L = ["# Direct-leader dip floor per external dataset (c8 at measured noise, amendment 3, A10)", "",
         "Produced by `Checks/c8_dip_floor.py --datasets` (c6 method, 5000 draws, seed 0, true D = 1). "
         "Noise: each dataset's measured speed noise per sampling step (`Results/stats/<name>/noise.json`, "
         "the larger of the second-difference and 5 s moving-average estimates on steady stretches). "
         "1 s data: noise at the 1 s samples, then linear interpolation to 0.1 s. Synthetic, plus "
         "leader-only slowdown depths; no event, D or label.", "",
         "Rule: floor = the smallest dip whose 95% range of D stays within 1 ± 0.05 (the largest such "
         "floor over a dataset's sampling steps). Excluded if fewer than "
         f"{MIN_EVENTS} platoon-leader v2 slowdowns have a depth at or above the floor.", "",
         "| Dataset | Step (s) | Noise (m/s) | " + " | ".join(f"{d} m/s" for d in DIPS_EXT) + " |",
         "| --- | --- | --- | " + " | ".join("---" for _ in DIPS_EXT) + " |"]
    verdicts = []
    for nm in names:
        rows, v = dataset_rows(nm)
        verdicts.append(v)
        for step in sorted({r["step"] for r in rows}):
            rr = [r for r in rows if r["step"] == step]
            L.append(f"| {nm} | {step} | {rr[0]['sd']:.4f} | " + " | ".join(
                f"{r['lo']:.3f}–{r['hi']:.3f}{' ✓' if r['within'] else ''}" for r in rr) + " |")
    L += ["", "✓: within 1 ± 0.05.", "", "| Dataset | Floor (m/s) | Leader slowdowns (v2) | "
          "At or above the floor | Verdict |", "| --- | --- | --- | --- | --- |"]
    for v in verdicts:
        L.append(f"| {v['dataset']} | {v['floor']} | {v['leader_slowdowns_v2']} | "
                 f"{v['at_or_above_floor']} | {'excluded: almost no leader dip clears the floor' if v['excluded'] else 'kept'} |")
    return "\n".join(L) + "\n", verdicts


def table():
    rows = []
    for depth in DIPS:
        r = {"dip": depth}
        for sd in SDS:
            lo, hi = d_noise_range(depth, sd)
            r[sd] = (float(lo), float(hi))
        r["within"] = {sd: bool(r[sd][0] >= 1 - TOL and r[sd][1] <= 1 + TOL) for sd in SDS}
        rows.append(r)
    return rows


def chosen_floor(rows, sd=0.02):
    ok = [r["dip"] for r in rows if r["within"][sd]]
    return min(ok) if ok else None


def markdown(rows):
    floor = chosen_floor(rows)
    L = ["# Direct-leader dip floor check (c8, amendment 2, A6)", "",
         "Produced by `Checks/c8_dip_floor.py` (same method as `Checks/c6_prereg_numbers.py`, part 1: "
         "20 s recovering cosine dip, true D = 1, independent white speed noise on leader and "
         "follower, depth = mean of the 5 s before the dip minus the minimum, 20000 draws, seed 0). "
         "Synthetic only: no openACC data, event, D or label was used.", "",
         "Rule (A6): the floor is the smallest listed dip whose 95% range of D at 2 cm/s noise "
         f"stays within 1 ± {TOL}.", "",
         "| Leader dip (m/s) | 95% range of D, 2 cm/s | Within 1 ± 0.05 | 95% range of D, 5 cm/s "
         "| Within 1 ± 0.05 |", "| --- | --- | --- | --- | --- |"]
    for r in rows:
        a, b = r[0.02], r[0.05]
        L.append(f"| {r['dip']} | {a[0]:.3f} to {a[1]:.3f} | {'yes' if r['within'][0.02] else 'no'} "
                 f"| {b[0]:.3f} to {b[1]:.3f} | {'yes' if r['within'][0.05] else 'no'} |")
    L += ["", f"**Chosen floor: {floor} m/s** (2 cm/s column)."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None, help="also write the table as markdown here")
    ap.add_argument("--datasets", nargs="*", default=None, help="external datasets (amendment 3)")
    args = ap.parse_args()
    if args.datasets:
        md, verdicts = datasets_markdown(args.datasets)
        Path(args.out or "floor_check_datasets.md").with_suffix(".json").write_text(
            json.dumps(verdicts, indent=1)) if args.out else None
    else:
        md = markdown(table())
    print(md)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md)
