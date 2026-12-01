"""c6: numbers behind two pre-registration choices (Docs/prereg_rationale.md).

1. Noise floor of the depth ratio D. A recovering cosine dip of depth d (20 s long)
   is given to leader and follower with no amplification (true D = 1). White speed
   noise of SD sd is added to each car independently. Depth = mean of the 5 s before
   the dip minus the minimum speed. Prints the 95% range of D.
2. Width of an AUROC interval for small event counts, from the Hanley and McNeil
   (1982) standard error at AUROC = 0.75. An approximation; score() gives the real
   bootstrap intervals once events exist.

Synthetic only. Touches no AstaZero data.
"""
import numpy as np

DT = 0.1


def d_noise_range(depth, sd, n=20000, dur=20.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, 5 + dur + 10, DT)
    in_dip = (t >= 5) & (t < 5 + dur)
    v = 20.0 - np.where(in_dip, depth * 0.5 * (1 - np.cos(2 * np.pi * (t - 5) / dur)), 0.0)

    def dip_depth(x):
        return x[:, :50].mean(axis=1) - x.min(axis=1)

    lead = v + rng.normal(0, sd, (n, t.size))
    foll = v + rng.normal(0, sd, (n, t.size))
    d = dip_depth(foll) / dip_depth(lead)
    return np.percentile(d, [2.5, 97.5])


def hanley_mcneil_se(auc, n_pos, n_neg):
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return np.sqrt(var)


if __name__ == "__main__":
    print("1. 95% range of D when the true D is 1")
    for sd in (0.02, 0.05):
        for depth in (2, 3, 5):
            lo, hi = d_noise_range(depth, sd)
            print(f"   speed noise {sd:.2f} m/s, dip {depth} m/s: {lo:.3f} to {hi:.3f}")
    print("2. Approximate 95% interval for AUROC = 0.75 (Hanley and McNeil)")
    for n in (5, 10, 20, 40):
        se = hanley_mcneil_se(0.75, n, n)
        print(f"   {n} growing, {n} dying: {0.75 - 1.96 * se:.2f} to {min(1.0, 0.75 + 1.96 * se):.2f}")
