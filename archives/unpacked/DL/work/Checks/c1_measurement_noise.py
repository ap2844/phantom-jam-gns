"""C1: how measurement noise and preprocessing bias naive estimates of the AR(1)
acceleration-noise parameters (sigma = innovation SD, rho = lag-1 persistence), and
whether a Kalman likelihood with known observation noise recovers them.
Truth: xi_t AR(1), rho = 0.95, stationary SD 0.3 m/s^2, dt = 0.1 s; drift set to zero
so only measurement effects remain.  v_{t+1} = v_t + dt * xi_t.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

DT = 0.1
RHO, SD_XI = 0.95, 0.3
SIG = SD_XI * np.sqrt(1 - RHO**2)


def truth(rng, T):
    xi = np.zeros(T)
    xi[0] = SD_XI * rng.standard_normal()
    e = rng.standard_normal(T)
    for t in range(1, T):
        xi[t] = RHO * xi[t - 1] + SIG * e[t]
    v = 20 + np.concatenate([[0], np.cumsum(xi[:-1]) * DT])
    return v, xi


def naive(a):
    a = a - a.mean()
    rho = np.dot(a[1:], a[:-1]) / np.dot(a[:-1], a[:-1])
    res = a[1:] - rho * a[:-1]
    return rho, res.std(), a.std()


def kalman_grid(Y, mask, r, rhos, sigs):
    """Batch Kalman log-likelihood over a (rho, sigma) grid for several series.
    Y: (R, T) speed observations; mask: (T,) bool, observed or not."""
    Rn, T = Y.shape
    rr, ss = np.meshgrid(rhos, sigs, indexing="ij")
    rr = rr.ravel()[:, None]; ss = ss.ravel()[:, None]
    G = rr.shape[0]
    first = np.argmax(mask)
    m0 = np.broadcast_to(Y[:, first], (G, Rn)).copy()
    m1 = np.zeros((G, Rn))
    P00 = np.full((G, Rn), 1.0); P01 = np.zeros((G, Rn)); P11 = np.broadcast_to(ss**2 / (1 - rr**2), (G, Rn)).copy()
    ll = np.zeros((G, Rn))
    R2 = r**2
    for t in range(first, T):
        if mask[t]:
            S = P00 + R2
            innov = Y[:, t][None, :] - m0
            ll += -0.5 * (np.log(2 * np.pi * S) + innov**2 / S)
            K0 = P00 / S; K1 = P01 / S
            m0 = m0 + K0 * innov; m1 = m1 + K1 * innov
            P00n = P00 - K0 * P00; P01n = P01 - K0 * P01; P11n = P11 - K1 * P01
            P00, P01, P11 = P00n, P01n, P11n
        # predict
        m0 = m0 + DT * m1; m1 = rr * m1
        P00n = P00 + 2 * DT * P01 + DT**2 * P11
        P01n = rr * (P01 + DT * P11)
        P11n = rr**2 * P11 + ss**2
        P00, P01, P11 = P00n, P01n, P11n
    best = np.argmax(ll, axis=0)
    return rr.ravel()[best], ss.ravel()[best]


def scenario(name, T, reps, seed=0):
    rng = np.random.default_rng(seed)
    rhos = np.linspace(0.80, 0.995, 40)
    sigs = np.geomspace(0.03, 0.30, 40)
    out_naive, Ys, mask = [], [], None
    for k in range(reps):
        v, xi = truth(rng, T)
        if name.startswith("A"):          # OXTS-like Doppler speed, 2 cm/s white, 10 Hz
            r = 0.02; y = v + r * rng.standard_normal(T); mask = np.ones(T, bool); a = np.diff(y) / DT
        elif name.startswith("B"):        # u-blox-like 5 Hz, 5 cm/s white, cubic spline to 10 Hz
            r = 0.05; idx = np.arange(0, T, 2); yr = v[idx] + r * rng.standard_normal(idx.size)
            y = np.full(T, np.nan); y[idx] = yr; mask = ~np.isnan(y)
            yi = CubicSpline(idx * DT, yr)(np.arange(idx[0], idx[-1] + 1) * DT); a = np.diff(yi) / DT
            y = np.nan_to_num(y)
        elif name.startswith("C"):        # Hefei-like, +-1 km/h read as 2 SD -> 0.14 m/s white, 10 Hz
            r = 0.14; y = v + r * rng.standard_normal(T); mask = np.ones(T, bool); a = np.diff(y) / DT
        elif name.startswith("D"):        # C followed by Savitzky-Golay (11 samples, order 2) on speed
            r = 0.14; y = v + r * rng.standard_normal(T); mask = np.ones(T, bool)
            a = np.diff(savgol_filter(y, 11, 2)) / DT
        out_naive.append(naive(a)); Ys.append(y)
    nv = np.array(out_naive)
    kr, ks = kalman_grid(np.array(Ys), mask, r, rhos, sigs)
    tn = naive(np.diff(truth(np.random.default_rng(99), 200_000)[0]) / DT)
    print(f"{name:<34} T={T:>5} ({T*DT/60:4.1f} min) | naive rho {nv[:,0].mean():+.3f} [{np.percentile(nv[:,0],5):+.3f},{np.percentile(nv[:,0],95):+.3f}]"
          f"  naive sigma {nv[:,1].mean():.3f}  naive SD(a) {nv[:,2].mean():.3f} | Kalman rho {kr.mean():.3f} [{np.percentile(kr,5):.3f},{np.percentile(kr,95):.3f}] sigma {ks.mean():.3f}")


if __name__ == "__main__":
    print(f"truth: rho = {RHO}, sigma = {SIG:.4f} m/s^2, SD(xi) = {SD_XI}")
    for T in [6000, 600]:
        for name in ["A OXTS 2 cm/s, 10 Hz", "B u-blox 5 cm/s, 5 Hz -> spline", "C Hefei-like 0.14 m/s, 10 Hz", "D C + Savitzky-Golay(11,2)"]:
            if name.startswith("D"):
                # Kalman line for D is not meaningful (smoothing breaks the white-noise model); naive only
                pass
            scenario(name, T, reps=20 if T == 6000 else 40)
