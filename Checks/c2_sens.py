import numpy as np, importlib.util, sys
spec = importlib.util.spec_from_file_location("c2", "c2_noise_injection.py"); c2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(c2)
fs, fv, fdv = c2.SETS["U"]
for tau in [5.0, 20.0, 60.0]:
    x, v = c2.simulate(fs, fv, fdv, T=120_000, tau_lead=tau, seed=3)
    s, dv, vf, a = c2.samples(x)
    rng = np.random.default_rng(7); N = s.size
    corr = np.corrcoef(s, vf)[0, 1]
    row = []
    for eta in [0.02, 0.04, 0.06, 0.08, 0.1, 0.15]:
        Vf, Pf = c2.rw_noise(rng, N, eta); Vl, Pl = c2.rw_noise(rng, N, eta)
        g = c2.fit(s + Pl - Pf, dv + Vl - Vf, vf + Vf, a - Vf / c2.DT)
        e = c2.fit(s + Pl - Pf, dv + Vl - Vf, vf + Vf, a)
        row.append(f"eta={eta:.2f}({eta/vf.std():.3f} SDv): gns {c2.margin(*g):+.3f} eiv {c2.margin(*e):+.3f}")
    print(f"tau_lead={tau:>4}s  SD v={vf.std():.2f}  SD dv={dv.std():.2f}  corr(s,v)={corr:.3f}")
    for r in row: print("   ", r)
