"""c8: direct-leader dip floor for pre-registration amendment 2 (A6).

The same method as c6, part 1 (its d_noise_range, imported unchanged): a recovering cosine dip of
depth d (20 s long) is given to leader and follower with no amplification (true D = 1). White speed
noise of SD sd is added to each car independently. Depth = mean of the 5 s before the dip minus the
minimum speed. 20000 draws, seed 0. Prints the 95% range of D for small dips.

Rule fixed before running (amendment 2, A6): the floor is the smallest listed dip whose 95% range
at 2 cm/s stays within 1 +/- 0.05, the dead band of the primary label.

Synthetic only. Touches no openACC data, event, D or label.
Run from inside Checks/:  python c8_dip_floor.py [--out ../Results/events_v3/floor_check.md]
"""
import argparse
from pathlib import Path

from c6_prereg_numbers import d_noise_range

DIPS = (0.5, 0.75, 1.0, 1.5, 2.0)
SDS = (0.02, 0.05)
TOL = 0.05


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
    args = ap.parse_args()
    md = markdown(table())
    print(md)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md)
