"""C5 label check (11 Nov 2026): SD ratio R vs depth ratio D on a noise-free linear 5-car platoon.
Result: the stable set S gets R = 1.16 when the leader slows and does not recover (D = 1.00);
U shrinks a 12 s dip (D 0.98) and grows a 20 s one (D 1.07)."""
import numpy as np
DT=.1
def platoon(sl, vl_dev, n=4, noise=0.0, seed=0):
    fs,fv,fd=sl; rng=np.random.default_rng(seed)
    T=len(vl_dev); v=np.zeros((T,n+1)); x=np.zeros((T,n+1)); v[:,0]=vl_dev; x[:,0]=np.cumsum(vl_dev)*DT
    xi=np.zeros(n); rho=.95; sig=noise
    for t in range(T-1):
        s=x[t,:-1]-x[t,1:]; dv=v[t,:-1]-v[t,1:]
        xi=rho*xi+sig*np.sqrt(1-rho**2)*rng.standard_normal(n)
        a=fs*s+fd*dv+fv*v[t,1:]+xi
        v[t+1,1:]=v[t,1:]+DT*a; x[t+1,1:]=x[t,1:]+DT*v[t+1,1:]
    return v
def smooth(t,t0,dur): return 0.5*(1-np.cos(np.pi*np.clip((t-t0)/dur,0,1)))
t=np.arange(0,120,DT)
leaders={"permanent drop 3 m/s over 6 s": -3*smooth(t,40,6),
         "dip 3 m/s, 6 s down 6 s up": -3*(smooth(t,40,6)-smooth(t,46,6)),
         "dip 3 m/s, 10 s down 10 s up (period 20 s)": -3*(smooth(t,40,10)-smooth(t,50,10))}
sets={"U (m=-0.110)":(0.3666,-0.3668,0.5170),"S (m=+0.254)":(0.9165,-0.9171,0.8174),
      "strongly unstable (fs .37, fv -.15, fdv .2: m=-0.33)":(0.37,-0.15,0.20)}
for sn,sl in sets.items():
    fs,fv,fd=sl; w=np.linspace(1e-3,3,30000); G=np.abs((fs+1j*w*fd)/(fs-w**2+1j*w*(fd-fv)))
    print(f"\n{sn}: peak |G| {G.max():.3f} at {w[G.argmax()]:.2f} rad/s; 4 followers -> {G.max()**4:.2f}")
    for ln,vl in leaders.items():
        v=platoon(sl,vl)
        imin=np.argmin(vl); 
        # window: 10 s before to 30 s after the leader's lowest speed (for the permanent drop argmin is the first minimum sample)
        a,b=imin-100,imin+300
        R=v[a:b,-1].std()/v[a:b,0].std()
        over=(v[:,-1].min())/(vl.min())      # depth ratio: deepest dip of last car / leader
        print(f"   {ln:45s} R(SD)={R:.3f}  depth ratio={over:.3f}")
# noise only: stable set S, constant-speed leader with small wobble -> R?
print("\nnoise effect on R (set S, dip 6+6, AR(1) driver noise SD):")
for sd in [0,0.1,0.3]:
    Rs=[]
    for seed in range(200):
        v=platoon(sets["S (m=+0.254)"],leaders["dip 3 m/s, 6 s down 6 s up"],noise=sd,seed=seed); imin=460; Rs.append(v[imin-100:imin+300,-1].std()/v[imin-100:imin+300,0].std())
    Rs=np.array(Rs); print(f"   noise SD {sd}: R median {np.median(Rs):.3f}, 5-95% {np.quantile(Rs,.05):.3f}-{np.quantile(Rs,.95):.3f}, share R>1: {(Rs>1).mean():.2f}")
