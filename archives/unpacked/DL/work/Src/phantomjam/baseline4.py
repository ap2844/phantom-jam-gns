"""Registered IDM + AR(1): conditional speed-observation Kalman fit and 20-seed replay."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from phantomjam.config import repo_root
from phantomjam.learn_data import load_learning_data, TYPES
from phantomjam.baseline3_idm import IDM, njit
from phantomjam.kalman import kalman_nll
from phantomjam.replay import replay_events
from phantomjam.assess import score_available


@njit(cache=True)
def kalman_scalar(speed, acceleration, rho, sigma, obs_sd=.02, dt=.1):
    """Scalar expansion of the dense reference, identical initialization and state timing."""
    mv, mx = speed[0], 0.
    pvv, pvx, pxx = obs_sd*obs_sd, 0., sigma*sigma
    q = sigma*sigma*(1-rho*rho)
    nll = 0.
    for k in range(1,len(speed)):
        mv, mx = mv+dt*(acceleration[k-1]+mx), rho*mx
        vv = pvv+2*dt*pvx+dt*dt*pxx
        vx = rho*(pvx+dt*pxx)
        xx = rho*rho*pxx+q
        error = speed[k]-mv
        var = vv+obs_sd*obs_sd
        nll += .5*(np.log(2*np.pi*var)+error*error/var)
        kv, kx = vv/var, vx/var
        mv, mx = mv+kv*error, mx+kx*error
        pvv, pvx, pxx = vv-kv*vv, vx-kv*vx, xx-kx*vx
    return nll


def validate_scalar():
    rng = np.random.default_rng(829)
    v = 20+np.cumsum(rng.normal(0,.02,80))
    a = rng.normal(0,.1,len(v))
    for rho,sigma in ((.1,.05),(.8,.3),(.999,.9)):
        expected = kalman_nll(v,a,rho,sigma)
        actual = kalman_scalar(v,a,rho,sigma)
        if not np.isclose(actual,expected,rtol=1e-10,atol=1e-10):
            raise ArithmeticError(f'Scalar/dense likelihood mismatch: {actual} vs {expected}')


def idm_recorded(frame, p):
    s, v, dv = frame.gap.to_numpy(), frame.v.to_numpy(), frame.dv.to_numpy()
    v0,T,s0,a,b = p
    star = s0+np.maximum(0.,v*T-v*dv/(2*np.sqrt(a*b)))
    return a*(1-(v/v0)**4-(star/np.maximum(s,.001))**2)


def run_baseline4(data=None, idm_dir=None, out_dir=None):
    validate_scalar()
    data = data or load_learning_data()
    idm_dir = Path(idm_dir or repo_root()/'Results/runs/baseline3_idm')
    fitted = json.loads((idm_dir/'fit.json').read_text())
    out = Path(out_dir or repo_root()/'Results/runs/baseline4_idm_ar1')
    out.mkdir(parents=True,exist_ok=True)
    begin = time.perf_counter()
    residuals = {}
    for typ in TYPES:
        cache = out/f'{typ.lower()}_residual.json'
        if cache.exists():
            residuals[typ] = json.loads(cache.read_text())
            continue
        pairs = data['pairs']
        train = pairs[(pairs.registered_split == 'train') & (pairs.controller_type == typ)]
        chunks = []
        for _,f in train.groupby('chunk_id',observed=True):
            f = f.sort_values('t')
            chunks.append((np.ascontiguousarray(f.v.to_numpy(float)),
                           np.ascontiguousarray(idm_recorded(f,fitted[typ]['parameters']))))
        def objective(z):
            return sum(kalman_scalar(v,a,z[0],np.exp(z[1])) for v,a in chunks)
        fit = minimize(objective,[.97,np.log(.3)],method='L-BFGS-B',
                       bounds=[(0.,.9999),(-8.,3.)])
        rho,sigma = float(fit.x[0]),float(np.exp(fit.x[1]))
        residuals[typ] = {'rho':rho,'sigma':sigma,'sigma_stationary':sigma,
                          'sigma_innovation':float(sigma*np.sqrt(1-rho*rho)),
                          'nll':float(fit.fun),'converged':bool(fit.success),'message':str(fit.message),
                          'n_training_chunks':len(chunks),'n_training_rows':len(train),
                          'rho_bounds':[0.,.9999],'observation_noise_mps':.02,
                          'scalar_dense_check':'passed',
                          'interpretation':'Conditional speed likelihood; includes model mismatch, not pure driver randomness'}
        cache.write_text(json.dumps(residuals[typ],indent=2))
        print(json.dumps({'controller':typ,**residuals[typ]}),flush=True)
    (out/'residuals.json').write_text(json.dumps(residuals,indent=2))
    model = IDM(fitted)
    events = data['events'][data['events'].split == 'test']
    predictions = []
    for seed in range(20):
        cache = out/f'predictions_seed{seed}.json'
        if cache.exists():
            import pandas as pd
            pred = pd.read_json(cache)
        else:
            pred = replay_events(model,data['pairs'],events,noise=residuals,seed=seed)
            pred.to_json(cache,orient='records',indent=2)
        predictions.append(pred)
    # Require a complete prediction in every seed. No failed seed or pair is silently removed.
    pred = predictions[0].copy()
    values = np.stack([p.D_hat.to_numpy(float) for p in predictions])
    pred['D_hat'] = values.mean(0)
    pred['D_hat_seed_sd'] = values.std(0,ddof=1)
    pred['failed'] = np.stack([p.failed.to_numpy(bool) for p in predictions]).any(0)
    pred['non_positive_gap'] = np.stack([p.non_positive_gap.to_numpy(bool) for p in predictions]).any(0)
    pred['still_falling'] = np.stack([p.still_falling.to_numpy(bool) for p in predictions]).any(0)
    pred['speed_rmse'] = np.stack([p.speed_rmse.to_numpy(float) for p in predictions]).mean(0)
    pred['gap_rmse'] = np.stack([p.gap_rmse.to_numpy(float) for p in predictions]).mean(0)
    pred.to_json(out/'predictions.json',orient='records',indent=2)
    summary,_ = score_available(pred,events)
    (out/'evaluation.json').write_text(json.dumps(summary,indent=2,default=str))
    (out/'manifest.json').write_text(json.dumps({'status':'completed','n_seeds':20,'seeds':list(range(20)),
        'fit_split':'registered train','seconds':time.perf_counter()-begin,
        'scalar_dense_check':'passed','sigma_convention':'stationary','rho_bounds':[0.,.9999],
        'observation_noise_mps':.02,'test_used_for_selection':False},indent=2))
    return residuals,pred,out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--idm-dir')
    p.add_argument('--out-dir')
    a = p.parse_args()
    run_baseline4(idm_dir=a.idm_dir,out_dir=a.out_dir)


def fit_model_ar1(data, model, out_file):
    """Train-only conditional residual fits for a frozen learned drift, not joint optimization.

    Uses the actual learning train subset (excludes internal early-stopping validation),
    scalar speed-only Kalman likelihood and independently resets the latent state per chunk.
    Gap observation noise is not in this conditional fit; report that limitation explicitly.
    """
    import torch
    validate_scalar()
    out_file = Path(out_file)
    if out_file.exists():
        return json.loads(out_file.read_text())
    model = model.cpu().eval()
    result = {}
    for c,typ in enumerate(TYPES):
        frame = data['train']['frame']
        frame = frame[frame.controller_type == typ].copy()
        with torch.no_grad():
            x = torch.as_tensor(frame[['gap','dv','v']].to_numpy(np.float32))
            controller = torch.full((len(frame),),c,dtype=torch.long)
            frame['drift_a'] = model(x,controller).numpy()
        chunks = [(np.ascontiguousarray(f.sort_values('t').v.to_numpy(float)),
                   np.ascontiguousarray(f.sort_values('t').drift_a.to_numpy(float)))
                  for _,f in frame.groupby('chunk_id',observed=True)]
        def objective(z):
            return sum(kalman_scalar(v,a,z[0],np.exp(z[1])) for v,a in chunks)
        opt = minimize(objective,[.97,np.log(.3)],method='L-BFGS-B',bounds=[(0.,.9999),(-8.,3.)])
        rho,sigma = float(opt.x[0]),float(np.exp(opt.x[1]))
        result[typ] = {'rho':rho,'sigma':sigma,'sigma_stationary':sigma,
                       'sigma_innovation':float(sigma*np.sqrt(1-rho*rho)),
                       'nll':float(opt.fun),'converged':bool(opt.success),'message':str(opt.message),
                       'n_train_chunks':len(chunks),'n_train_rows':len(frame),
                       'observation_speed_sd_mps':.02,'gap_observation_noise_included':False,
                       'drift_frozen':True,'fit':'conditional speed likelihood, not joint drift/gap likelihood',
                       'interpretation':'Includes model mismatch and measurement effects, not pure driver randomness'}
    out_file.parent.mkdir(parents=True,exist_ok=True)
    out_file.write_text(json.dumps(result,indent=2))
    return result


if __name__ == '__main__':
    main()
