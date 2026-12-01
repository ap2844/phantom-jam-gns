"""C2 scaling (11 Nov 2026): does the flip point of set U under the GNS recipe scale with the speed spread?
Population least squares with analytic noise covariance; run from this folder (loads c2_noise_injection.py).
Result: eta*/speed SD = 4.5-5.1% across an 8-fold change in speed spread; 3.2-6.5% across leader time scales 60-5 s."""
import numpy as np, importlib.util
spec=importlib.util.spec_from_file_location("c2","c2_noise_injection.py"); c2=importlib.util.module_from_spec(spec); spec.loader.exec_module(c2)
DT=c2.DT
# unit-eta noise covariance (population), from a big sample
rng=np.random.default_rng(0); K=2_000_000
Vf,Pf=c2.rw_noise(rng,K,1.0); Vl,Pl=c2.rw_noise(rng,K,1.0)
Nmat=np.column_stack([Pl-Pf, Vl-Vf, Vf])           # noise on (s, dv, v)
CN=np.cov(Nmat.T); cNV=np.array([np.mean(Nmat[:,i]*Vf) for i in range(3)])
def flip(fs,fv,fdv,**kw):
    x,v=c2.simulate(fs,fv,fdv,T=150_000,**kw)
    s,dv,vf,a=c2.samples(x)
    X=np.column_stack([s,dv,vf]); X=X-X.mean(0); CX=np.cov(X.T); cXa=X.T@(a-a.mean())/len(a)
    def m(eta,gns=True):
        b=np.linalg.solve(CX+eta**2*CN, cXa-(eta**2*cNV/DT if gns else 0))
        return c2.margin(b[0],b[2],b[1])
    # the first sign change: scan
    es=np.geomspace(1e-3,5,4000); ms=np.array([m(e) for e in es]); i=np.argmax(ms>0); e=es[i] if ms[i]>0 else np.nan
    # residual SD of v given (s,dv)
    A=np.column_stack([s,dv]); A=A-A.mean(0); r=vf-vf.mean()-A@np.linalg.lstsq(A,vf-vf.mean(),rcond=None)[0]
    return e, vf.std(), r.std(), m(0)
U=c2.SETS["U"]
print("case                       eta*   SDv   resSD   eta*/SDv  eta*/resSD")
for lab,kw in [("base sd1.5 tau20 an.3",{}),("sd_lead 0.75",dict(sd_lead=.75)),("sd_lead 3",dict(sd_lead=3.)),("sd_lead 6",dict(sd_lead=6.)),
               ("acc_noise .15",dict(acc_noise=.15)),("acc_noise .6",dict(acc_noise=.6)),("tau 5",dict(tau_lead=5.)),("tau 60",dict(tau_lead=60.)),
               ("sd6 an1.2 (all x4)",dict(sd_lead=6.,acc_noise=1.2))]:
    e,sv,rs,m0=flip(*U,seed=3,**kw)
    print(f"{lab:26s} {e:6.3f} {sv:5.2f} {rs:6.3f}  {e/sv:7.3f}  {e/rs:7.3f}   m0={m0:+.3f}")
