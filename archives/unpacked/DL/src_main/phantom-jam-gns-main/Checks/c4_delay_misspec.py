"""C4: a memoryless drift + AR(1) noise fitted to a follower with a response delay.
Truth: a(t) = fs*s(t-tau) + fdv*dv(t-tau) + fv*v(t-tau) + xi(t), xi AR(1) rho 0.95, SD 0.3.
Compare the true peak leader->follower gain (with delay) to the learned memoryless model's
margin and peak gain, fitted by the AR(1) likelihood (profile over rho)."""
import numpy as np
DT = 0.1
def margin(fs, fv, fdv): return 0.5*fv**2 - fdv*fv - fs
def peak_gain(fs, fv, fdv, tau, w=np.geomspace(0.005, 3, 4000)):
    s = 1j*w; e = np.exp(-s*tau)
    G = e*(fs + s*fdv) / (s**2 + e*(fs + s*(fdv - fv)))
    k = np.argmax(np.abs(G)); return np.abs(G)[k], w[k]
def simulate(fs, fv, fdv, tau, T, rng, rho=0.95, sd_xi=0.3, n_f=5):
    d = int(round(tau/DT)); n = n_f+1
    v = np.zeros((T, n)); x = np.zeros((T, n)); a = np.zeros((T, n))
    sig = sd_xi*np.sqrt(1-rho**2); xi = sd_xi*rng.standard_normal(n_f); sdl = 1.5*np.sqrt(2*DT/20)
    for t in range(T-1):
        a[t,0] = -v[t,0]/20 + sdl/DT*rng.standard_normal()
        td = max(t-d, 0)
        s = x[td,:-1]-x[td,1:]; dv = v[td,:-1]-v[td,1:]
        a[t,1:] = fs*s + fdv*dv + fv*v[td,1:] + xi
        xi = rho*xi + sig*rng.standard_normal(n_f)
        v[t+1] = v[t]+DT*a[t]; x[t+1] = x[t]+DT*v[t+1]
    return (x[:-1,:-1]-x[:-1,1:])[500:], (v[:-1,:-1]-v[:-1,1:])[500:], v[:-1,1:][500:], a[:-1,1:][500:]
def fit(s, dv, vf, a):
    best = None
    for r in np.arange(0.0, 0.996, 0.005):
        X = np.stack([s, dv, vf, np.ones_like(s)], -1); Xq = (X[1:]-r*X[:-1]).reshape(-1,4); aq = (a[1:]-r*a[:-1]).ravel()
        b, *_ = np.linalg.lstsq(Xq, aq, rcond=None); res = aq-Xq@b; ll = -0.5*res.size*np.log(res.var())
        if best is None or ll > best[0]: best = (ll, r, b)
    return best
rng = np.random.default_rng(5)
for name, (fs, fv, fdv) in {"S": (0.9165, -0.9171, 0.8174), "U": (0.3666, -0.3668, 0.5170)}.items():
    for tau in [0.0, 0.5, 1.0]:
        g, w = peak_gain(fs, fv, fdv, tau)
        _, r, b = fit(*simulate(fs, fv, fdv, tau, 18000, rng))
        gl, wl = peak_gain(b[0], b[2], b[1], 0.0)
        print(f"set {name} tau={tau:.1f}s | true peak |G| {g:.3f} at {w:.2f} rad/s (m without delay {margin(fs,fv,fdv):+.3f}) | "
              f"learned memoryless: rho {r:.3f}, slopes fs {b[0]:.3f} fv {b[2]:.3f} fdv {b[1]:.3f}, m {margin(b[0],b[2],b[1]):+.3f}, peak |G| {gl:.3f}")
