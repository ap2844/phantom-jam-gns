"""C2: does GNS-style training-noise injection push a learned linear car-following
margin up (toward stable) or down?  Population least squares on a simulated open
platoon with known linear slopes.  Delta v = v_leader - v.  m = 0.5 fv^2 - fdv fv - fs.
Variants:
  gns   : random-walk velocity noise on every vehicle's position history, target
          acceleration corrected so the next velocity matches the truth (GNS practice)
  eiv   : same noisy inputs, target left uncorrected (plain input noise)
  vonly : GNS-corrected, but noise only on the follower's own last velocity
"""
import numpy as np

DT = 0.1
SETS = {"U": (0.3666, -0.3668, 0.5170), "S": (0.9165, -0.9171, 0.8174)}


def margin(fs, fv, fdv):
    return 0.5 * fv**2 - fdv * fv - fs


def simulate(fs, fv, fdv, n_f=5, T=200_000, sd_lead=1.5, tau_lead=20.0, acc_noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    n = n_f + 1
    v = np.zeros((T, n)); x = np.zeros((T, n))
    x[0] = -np.arange(n) * 0.0  # deviations from equilibrium positions
    a_lead_sd = sd_lead * np.sqrt(2 * DT / tau_lead)
    acc = np.zeros((T, n))
    for t in range(T - 1):
        # leader: OU speed deviation
        acc[t, 0] = (-v[t, 0] / tau_lead) + a_lead_sd / DT * rng.standard_normal()
        s = x[t, :-1] - x[t, 1:]
        dv = v[t, :-1] - v[t, 1:]
        acc[t, 1:] = fs * s + fdv * dv + fv * v[t, 1:] + acc_noise * rng.standard_normal(n_f)
        v[t + 1] = v[t] + DT * acc[t]
        x[t + 1] = x[t] + DT * v[t + 1]
    return x, v


def samples(x, burn=2000):
    # inputs at time t from positions t-1, t; target from t-1, t, t+1
    T, n = x.shape
    t = np.arange(burn, T - 1)
    vf = (x[t, 1:] - x[t - 1, 1:]) / DT
    vl = (x[t, :-1] - x[t - 1, :-1]) / DT
    s = x[t, :-1] - x[t, 1:]
    a = (x[t + 1, 1:] - 2 * x[t, 1:] + x[t - 1, 1:]) / DT**2
    return s.ravel(), (vl - vf).ravel(), vf.ravel(), a.ravel()


def rw_noise(rng, N, eta, nvel=5):
    """GNS random-walk noise: velocity noise V_k (k=1..nvel) with std eta at the last step;
    position noise at the last frame = DT * sum_k V_k."""
    inc = rng.standard_normal((N, nvel)) * eta / np.sqrt(nvel)
    V = np.cumsum(inc, axis=1)
    return V[:, -1], DT * V.sum(axis=1)


def fit(s, dv, v, a):
    X = np.column_stack([s, dv, v, np.ones_like(s)])
    beta, *_ = np.linalg.lstsq(X, a, rcond=None)
    fs, fdv, fv = beta[0], beta[1], beta[2]
    return fs, fv, fdv


def run(name, eta_list, seed=1):
    fs, fv, fdv = SETS[name]
    x, v = simulate(fs, fv, fdv, seed=seed)
    s, dv, vf, a = samples(x)
    N = s.size
    rng = np.random.default_rng(seed + 100)
    print(f"\nSet {name}: true m = {margin(fs, fv, fdv):+.3f}; input SD s={s.std():.2f} m, dv={dv.std():.2f} m/s, v={vf.std():.2f} m/s; N={N}")
    print(f"{'eta (m/s)':>9} | {'gns m':>8} {'eiv m':>8} {'vonly m':>8} | gns slopes (fs, fv, fdv)          | eiv slopes (fs, fv, fdv)")
    for eta in eta_list:
        Vf, Pf = rw_noise(rng, N, eta)
        Vl, Pl = rw_noise(rng, N, eta)
        s_n = s + Pl - Pf
        dv_n = dv + Vl - Vf
        v_n = vf + Vf
        a_gns = a - Vf / DT
        g = fit(s_n, dv_n, v_n, a_gns)
        e = fit(s_n, dv_n, v_n, a)
        vo = fit(s, dv - Vf, vf + Vf, a_gns)
        print(f"{eta:9.3f} | {margin(*g):+8.3f} {margin(*e):+8.3f} {margin(*vo):+8.3f} | "
              f"({g[0]:.3f}, {g[1]:.3f}, {g[2]:.3f}) | ({e[0]:.3f}, {e[1]:.3f}, {e[2]:.3f})")


if __name__ == "__main__":
    etas = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
    for name in ["U", "S"]:
        run(name, etas)
