"""C7: how long must the dip search window run past the leader's recovery?

Synthetic only. No AstaZero data, no events, no follower responses from real runs.

Setup: a 5-car chain. Car 1 (leader) follows a prescribed dip: falls by H over 10 s,
holds 5 s, then rises back (quick: 15 s, slow: 45 s). Each follower i responds to the
car ahead with a pure delay tau_i and a first-order lag T:
    dev_i' = (g * dev_{i-1}(t - tau_i) - dev_i) / T
with gain g = 1 (neutral), so the true pair ratio D is close to 1 and any change in D
with the window comes from truncation, not from amplification.

Window: from the leader's fall start to the leader's recovery time (first time the
leader is back within 1 m/s of its start level) plus a margin M. Depth = start level
minus lowest speed in the window. The reference is the same depth with a window that
runs to the end of the simulation.

Reported: the largest |D(M) - D(inf)| over scenarios, per follower position, for each M.
Criterion fixed in advance: the shortest M with every error below 0.025 (half the 0.05
dead band of the primary label).

Run from anywhere: python Checks/c7_search_margin.py
"""
import itertools
import numpy as np

DT = 0.1
T_END = 260.0
T0 = 20.0          # leader's fall starts here
V0 = 20.0
MARGINS = [0, 10, 20, 30, 40]
TAUS = [0.5, 1.0, 2.0, 3.0]    # assumed delay per car (s)
LAGS = [1.0, 3.0]              # assumed first-order lag (s)
DEPTHS = [2.0, 3.0, 5.0]
RISES = [15.0, 45.0]
GAIN = 1.0
LIMIT = 0.025
N_CARS = 5


def leader_dev(depth, rise):
    t = np.arange(0, T_END, DT)
    dev = np.zeros_like(t)
    fall = (t >= T0) & (t < T0 + 10)
    dev[fall] = -depth * 0.5 * (1 - np.cos(np.pi * (t[fall] - T0) / 10))
    hold = (t >= T0 + 10) & (t < T0 + 15)
    dev[hold] = -depth
    up = (t >= T0 + 15) & (t < T0 + 15 + rise)
    dev[up] = -depth * 0.5 * (1 + np.cos(np.pi * (t[up] - T0 - 15) / rise))
    return t, dev


def simulate(depth, rise, tau, lag):
    t, lead = leader_dev(depth, rise)
    devs = [lead]
    d = int(round(tau / DT))
    for _ in range(N_CARS - 1):
        ahead = devs[-1]
        x = np.zeros_like(ahead)
        for k in range(len(t) - 1):
            src = ahead[k - d] if k - d >= 0 else 0.0
            x[k + 1] = x[k] + DT * (GAIN * src - x[k]) / lag
        devs.append(x)
    return t, devs


def depth_in_window(t, dev, t_end):
    m = (t >= T0) & (t <= t_end)
    return -dev[m].min()


def main():
    worst = {M: np.zeros(N_CARS - 1) for M in MARGINS}
    for depth, rise, tau, lag in itertools.product(DEPTHS, RISES, TAUS, LAGS):
        t, devs = simulate(depth, rise, tau, lag)
        lead = devs[0]
        rec = t[(t > T0 + 15) & (lead >= -1.0)][0]
        ref = [depth_in_window(t, d, t[-1]) for d in devs]
        for M in MARGINS:
            dep = [depth_in_window(t, d, rec + M) for d in devs]
            for p in range(N_CARS - 1):
                D = dep[p + 1] / dep[p]
                D_ref = ref[p + 1] / ref[p]
                worst[M][p] = max(worst[M][p], abs(D - D_ref))
    print("Largest |D(M) - D(unlimited window)| over all scenarios")
    print("scenarios: dip", DEPTHS, "m/s; leader rise", RISES, "s; delay per car", TAUS,
          "s; lag", LAGS, "s; gain", GAIN)
    print("margin (s) | pair 1-2   2-3   3-4   4-5 | max")
    for M in MARGINS:
        w = worst[M]
        print(f"{M:10d} | " + "  ".join(f"{x:5.3f}" for x in w) + f" | {w.max():.3f}")
    ok = [M for M in MARGINS if worst[M].max() < LIMIT]
    print(f"\nShortest margin with every error < {LIMIT}:", ok[0] if ok else "none in grid")


if __name__ == "__main__":
    main()
