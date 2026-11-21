"""C3: can a linear drift and AR(1) noise be told apart on short runs, and does the
margin keep its sign along the rho profile?  Clean (noise-free) observations, so this
isolates the drift/noise confounding.  Platoon of 5 followers behind an OU leader,
drift = set U (m = -0.110), noise AR(1) rho = 0.95, SD 0.3 m/s^2.
For each rho on a grid: quasi-difference (a_t - rho a_{t-1}) on (x_t - rho x_{t-1}),
OLS -> slopes, sigma, Gaussian log-likelihood.  Report the profile maximiser, the
1.92-log-lik interval (approx. 95%), and the margin range over that interval.
Also: a misspecified 'white-noise' fit (rho = 0), which is what an MSE-trained
deterministic network does.
"""
import numpy as np

DT = 0.1
FS, FV, FDV = 0.3666, -0.3668, 0.5170


def margin(fs, fv, fdv):
    return 0.5 * fv**2 - fdv * fv - fs


def simulate(T, rng, rho=0.95, sd_xi=0.3, n_f=5, sd_lead=1.5, tau_lead=20.0):
    n = n_f + 1
    v = np.zeros((T, n)); x = np.zeros((T, n)); a = np.zeros((T, n))
    sig = sd_xi * np.sqrt(1 - rho**2)
    xi = sd_xi * rng.standard_normal(n_f)
    a_lead_sd = sd_lead * np.sqrt(2 * DT / tau_lead)
    for t in range(T - 1):
        a[t, 0] = -v[t, 0] / tau_lead + a_lead_sd / DT * rng.standard_normal()
        s = x[t, :-1] - x[t, 1:]; dv = v[t, :-1] - v[t, 1:]
        a[t, 1:] = FS * s + FDV * dv + FV * v[t, 1:] + xi
        xi = rho * xi + sig * rng.standard_normal(n_f)
        v[t + 1] = v[t] + DT * a[t]; x[t + 1] = x[t] + DT * v[t + 1]
    s = x[:, :-1] - x[:, 1:]; dv = v[:, :-1] - v[:, 1:]
    return s[:-1], dv[:-1], v[:-1, 1:], a[:-1, 1:]


def profile(s, dv, vf, a, rhos):
    out = []
    for r in rhos:
        X = np.stack([s, dv, vf, np.ones_like(s)], axis=-1)  # (T, nf, 4)
        Xq = (X[1:] - r * X[:-1]).reshape(-1, 4)
        aq = (a[1:] - r * a[:-1]).ravel()
        b, *_ = np.linalg.lstsq(Xq, aq, rcond=None)
        res = aq - Xq @ b
        sig2 = res.var()
        ll = -0.5 * res.size * (np.log(2 * np.pi * sig2) + 1)
        out.append((r, ll, margin(b[0], b[2], b[1]), np.sqrt(sig2)))
    return np.array(out)


if __name__ == "__main__":
    rhos = np.round(np.arange(0.0, 0.996, 0.005), 3)
    print("truth: rho 0.95, m -0.110; run length per follower, 5 followers pooled")
    for T_sec in [60, 300, 1800]:
        T = int(T_sec / DT) + 300
        res = []
        for rep in range(20):
            rng = np.random.default_rng(1000 * T_sec + rep)
            s, dv, vf, a = simulate(T, rng)
            s, dv, vf, a = s[300:], dv[300:], vf[300:], a[300:]
            P = profile(s, dv, vf, a, rhos)
            i = np.argmax(P[:, 1]); inside = P[:, 1] >= P[i, 1] - 1.92
            white = P[0]
            res.append((P[i, 0], P[i, 2], P[inside, 0].min(), P[inside, 0].max(), P[inside, 2].min(), P[inside, 2].max(), white[2]))
        R = np.array(res)
        sign_flip = np.mean((R[:, 4] < 0) & (R[:, 5] > 0))
        print(f"T={T_sec:>5}s | rho_hat {R[:,0].mean():.3f} (5-95%: {np.percentile(R[:,0],5):.3f}-{np.percentile(R[:,0],95):.3f}) | "
              f"m at max {R[:,1].mean():+.3f} (5-95%: {np.percentile(R[:,1],5):+.3f} to {np.percentile(R[:,1],95):+.3f}) | "
              f"mean profile-interval width in rho {np.mean(R[:,3]-R[:,2]):.3f} | share of runs whose interval spans m=0: {sign_flip:.2f} | "
              f"white-noise (MSE) fit m {R[:,6].mean():+.3f} (5-95%: {np.percentile(R[:,6],5):+.3f} to {np.percentile(R[:,6],95):+.3f})")
