"""Conditional gap-and-speed observation likelihood for a fixed learned drift.

The drift is evaluated once at recorded physical inputs and then treated as known forcing.
This is separate residual fitting, not joint drift optimization or a nonlinear state-feedback
likelihood. Sigma is the stationary acceleration-residual SD, not innovation SD.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from phantomjam.learn_data import TYPES

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        return lambda f: f


@njit(cache=True)
def _joint_nll(gap, speed, acceleration, leader_displacement, rho, sigma,
               gap_sd=.02, speed_sd=.02, dt=.1):
    """Sparse 3-state prediction and sequential independent observation updates."""
    ms, mv, mx = gap[0], speed[0], 0.
    p00, p11, p22 = gap_sd*gap_sd, speed_sd*speed_sd, sigma*sigma
    p01, p02, p12 = 0., 0., 0.
    q = sigma*sigma*(1-rho*rho)
    nll = 0.
    d2, d3, d4 = dt*dt, dt*dt*dt, dt*dt*dt*dt
    for k in range(1,len(speed)):
        a = acceleration[k-1]
        ms, mv, mx = (ms-dt*mv-d2*mx+leader_displacement[k-1]-d2*a,
                      mv+dt*mx+dt*a, rho*mx)
        # A P A.T with A=[[1,-dt,-dt²],[0,1,dt],[0,0,rho]].
        s00 = p00+d2*p11+d4*p22-2*dt*p01-2*d2*p02+2*d3*p12
        s01 = p01+dt*p02-dt*p11-2*d2*p12-d3*p22
        s02 = rho*(p02-dt*p12-d2*p22)
        s11 = p11+2*dt*p12+d2*p22
        s12 = rho*(p12+dt*p22)
        s22 = rho*rho*p22+q
        # Observe gap first. Its observation error is independent of speed error.
        var = s00+gap_sd*gap_sd
        if not np.isfinite(var) or var <= 0:
            return np.inf
        error = gap[k]-ms
        nll += .5*(np.log(2*np.pi*var)+error*error/var)
        ms, mv, mx = ms+s00/var*error, mv+s01/var*error, mx+s02/var*error
        p00, p01, p02 = s00-s00*s00/var, s01-s00*s01/var, s02-s00*s02/var
        p11, p12, p22 = s11-s01*s01/var, s12-s01*s02/var, s22-s02*s02/var
        # Then speed conditional on this time step's observed gap. The sum of these
        # scalar innovation likelihoods equals the simultaneous 2D Gaussian likelihood.
        var = p11+speed_sd*speed_sd
        if not np.isfinite(var) or var <= 0:
            return np.inf
        error = speed[k]-mv
        nll += .5*(np.log(2*np.pi*var)+error*error/var)
        ms, mv, mx = ms+p01/var*error, mv+p11/var*error, mx+p12/var*error
        s00, s01, s02, s11, s12, s22 = p00, p01, p02, p11, p12, p22
        p00, p01, p02 = s00-s01*s01/var, s01-s01*s11/var, s02-s01*s12/var
        p11, p12, p22 = s11-s11*s11/var, s12-s11*s12/var, s22-s12*s12/var
    return nll


def joint_nll(gap, speed, acceleration, leader_displacement, rho, sigma,
              gap_sd=.02, speed_sd=.02, dt=.1):
    """Public validated likelihood; score observations at t>=1 only.

    gap/speed have N observations. acceleration may have N or N-1 recorded-state values;
    leader_displacement has N-1 interval displacements x_lead[k+1]-x_lead[k].
    """
    gap, speed, acceleration, leader_displacement = [np.ascontiguousarray(x,dtype=np.float64)
        for x in (gap,speed,acceleration,leader_displacement)]
    n = len(speed)
    if any(a.ndim != 1 for a in (gap,speed,acceleration,leader_displacement)):
        raise ValueError('Likelihood inputs must be one-dimensional')
    if n < 2 or len(gap) != n or len(acceleration) not in (n,n-1) or len(leader_displacement) != n-1:
        raise ValueError('Inconsistent gap/speed/forcing lengths')
    if not all(np.isfinite(a).all() for a in (gap,speed,acceleration,leader_displacement)):
        raise ValueError('Nonfinite likelihood data')
    if not (abs(rho) < 1 and sigma > 0 and gap_sd > 0 and speed_sd > 0 and dt > 0):
        raise ValueError('Require |rho|<1 and positive sigma, observation SDs, dt')
    return float(_joint_nll(gap,speed,acceleration,leader_displacement,float(rho),float(sigma),
                            float(gap_sd),float(speed_sd),float(dt)))


def dense_joint_nll(gap, speed, acceleration, leader_displacement, rho, sigma,
                    gap_sd=.02, speed_sd=.02, dt=.1):
    """Independent dense simultaneous-observation reference, for numerical checks."""
    a = np.array([[1.,-dt,-dt*dt],[0.,1.,dt],[0.,0.,rho]])
    h = np.array([[1.,0.,0.],[0.,1.,0.]])
    r = np.diag([gap_sd*gap_sd,speed_sd*speed_sd])
    q = np.diag([0.,0.,sigma*sigma*(1-rho*rho)])
    p = np.diag([gap_sd*gap_sd,speed_sd*speed_sd,sigma*sigma])
    state = np.array([gap[0],speed[0],0.])
    nll = 0.
    for k in range(1,len(speed)):
        state = a@state+np.array([leader_displacement[k-1]-dt*dt*acceleration[k-1],
                                  dt*acceleration[k-1],0.])
        p = a@p@a.T+q
        innovation = np.array([gap[k],speed[k]])-h@state
        cov = h@p@h.T+r
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            raise ArithmeticError('Nonpositive innovation covariance')
        nll += .5*(2*np.log(2*np.pi)+logdet+innovation@np.linalg.solve(cov,innovation))
        gain = np.linalg.solve(cov,h@p).T
        state = state+gain@innovation
        # Joseph update keeps this independent reference symmetric and positive.
        rem = np.eye(3)-gain@h
        p = rem@p@rem.T+gain@r@gain.T
    return float(nll)


def validate_joint_filter():
    rng = np.random.default_rng(942)
    speed = 18+np.cumsum(rng.normal(0,.03,40))
    dl = np.full(39,1.8)
    gap = 25+np.r_[0.,np.cumsum(dl-.1*speed[1:])]+rng.normal(0,.01,40)
    acceleration = rng.normal(0,.1,40)
    for rho,sigma in ((0.,.01),(.8,.3),(.999,.9),(-.5,.1)):
        fast = joint_nll(gap,speed,acceleration,dl,rho,sigma)
        dense = dense_joint_nll(gap,speed,acceleration,dl,rho,sigma)
        if not np.isclose(fast,dense,rtol=1e-9,atol=1e-8):
            raise ArithmeticError(f'Joint filter disagrees with dense reference: {fast} vs {dense}')


def fit_joint_residual(data, model, out_file):
    """Separate train-only fits for all types, drift frozen at recorded covariates.

    Both observation SDs are .02 in their physical units. This conditional model treats the
    recorded leader displacement and drift covariates as known; their uncertainty is not fitted.
    The filtering transition is linear and intentionally does not apply a speed-floor clipping.
    """
    import torch
    validate_joint_filter()
    model = model.cpu().eval()
    frame = data['train']['frame'].copy()
    if 'split' in frame and not frame.split.eq('train').all():
        raise ValueError('Residual fitting received non-training rows')
    signature = hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        signature.update(name.encode())
        signature.update(value.detach().cpu().contiguous().numpy().tobytes())
    signature.update(str(frame.groupby('chunk_id',observed=True).size().to_dict()).encode())
    signature.update(frame[['gap','v','dv','x_lead','t']].to_numpy(np.float64).tobytes())
    signature = signature.hexdigest()
    out_file = Path(out_file)
    if out_file.exists():
        cached = json.loads(out_file.read_text())
        if all(t in cached and cached[t].get('fit_signature') == signature for t in TYPES):
            return cached
        raise ValueError('Existing residual fit belongs to a different drift or train split')
    result = {}
    partial = out_file.with_suffix('.partial.json')
    if partial.exists():
        cached = json.loads(partial.read_text())
        if any(v.get('fit_signature') != signature for v in cached.values()):
            raise ValueError('Partial residual fit belongs to a different drift or train split')
        result.update(cached)
    begin = time.perf_counter()
    for c,typ in enumerate(TYPES):
        if typ in result:
            continue
        f = frame[frame.controller_type == typ].copy()
        if f.empty:
            raise ValueError(f'No training samples for {typ}')
        with torch.no_grad():
            x = torch.as_tensor(f[['gap','dv','v']].to_numpy(np.float32))
            controller = torch.full((len(f),),c,dtype=torch.long)
            f['drift_a'] = model(x,controller).numpy()
        chunks = []
        for _,g in f.groupby('chunk_id',observed=True):
            g = g.sort_values('t')
            if len(g) < 2 or not np.allclose(np.diff(g.t),.1,atol=1e-5):
                raise ValueError('Residual fitting requires complete contiguous training chunks')
            chunk = tuple(np.ascontiguousarray(a,dtype=np.float64) for a in
                          (g.gap.to_numpy(),g.v.to_numpy(),g.drift_a.to_numpy(),np.diff(g.x_lead.to_numpy())))
            if not all(np.isfinite(a).all() for a in chunk):
                raise ValueError('Nonfinite conditional residual input')
            chunks.append(chunk)
        bounds = [(0.,.9999),(-8.,3.)]
        def objective(z):
            rho,sigma = float(z[0]),float(np.exp(z[1]))
            return float(sum(_joint_nll(s,v,a,dl,rho,sigma) for s,v,a,dl in chunks))
        fits = [minimize(objective,[rho,np.log(.3)],method='L-BFGS-B',bounds=bounds)
                for rho in (.5,.97,.995)]
        finite = [o for o in fits if np.isfinite(o.fun)]
        if not finite:
            raise FloatingPointError('All conditional residual fits returned nonfinite likelihoods')
        converged = [o for o in finite if o.success]
        opt = min(converged or finite,key=lambda o:o.fun)
        rho,sigma = float(opt.x[0]),float(np.exp(opt.x[1]))
        result[typ] = {'rho':rho,'sigma':sigma,'sigma_stationary_mps2':sigma,
            'sigma_innovation_mps2':float(sigma*np.sqrt(1-rho*rho)),
            'nll':float(opt.fun),'converged':bool(opt.success),'message':str(opt.message),
            'optimizer_iterations':int(opt.nit),'optimizer_evaluations':int(opt.nfev),
            'n_train_chunks':len(chunks),'n_train_rows':len(f),
            'observation_gap_sd_m':.02,'observation_speed_sd_mps':.02,
            'rho_bounds':[0.,.9999],'log_sigma_bounds':[-8.,3.],
            'rho_at_bound':bool(np.isclose(rho,0.,atol=1e-5) or np.isclose(rho,.9999,atol=1e-5)),
            'sigma_at_bound':bool(np.isclose(opt.x[1],-8.,atol=1e-5) or np.isclose(opt.x[1],3.,atol=1e-5)),
            'optimizer_starts':[.5,.97,.995],
            'optimizer_results':[{'nll':float(o.fun),'converged':bool(o.success)} for o in fits],
            'filter_dense_check':'passed','fit_signature':signature,
            'elapsed_seconds':time.perf_counter()-begin,
            'fit':'conditional gap+speed observation likelihood; learned drift frozen at recorded covariates',
            'joint_drift_optimization':False,'nonlinear_state_feedback_likelihood':False,
            'leader_and_covariate_uncertainty_modeled':False,
            'interpretation':'Residual includes model mismatch and measurement effects, not pure driver randomness'}
        print(json.dumps({'controller':typ,**result[typ]}),flush=True)
        out_file.parent.mkdir(parents=True,exist_ok=True)
        # A missing controller in this sidecar is explicitly incomplete, and resumes safely.
        partial.write_text(json.dumps(result,indent=2))
    out_file.write_text(json.dumps(result,indent=2))
    return result


def main():
    from phantomjam.learn_data import load_learning_data
    from phantomjam.training import load_model
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--out-file',required=True)
    a = p.parse_args()
    model,_ = load_model(a.checkpoint)
    fit_joint_residual(load_learning_data(),model,a.out_file)


if __name__ == '__main__':
    main()
