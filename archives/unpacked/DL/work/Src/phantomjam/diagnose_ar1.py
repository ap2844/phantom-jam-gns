"""Supplementary audit of registered IDM+AR(1); never rewrites baseline artifacts."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from phantomjam.config import repo_root
from phantomjam.learn_data import load_learning_data, TYPES
from phantomjam.baseline3_idm import IDM
from phantomjam.baseline4 import kalman_scalar, idm_recorded, validate_scalar
from phantomjam.kalman import kalman_nll
from phantomjam.evaluate import spearman
from phantomjam.replay import replay_events, event_series, measured_prediction

KEY = ['event_id','pair_id']


def align_predictions(reference, prediction):
    """Require exactly the same unique keys, then explicitly align; never trust row positions."""
    if reference.duplicated(KEY).any() or prediction.duplicated(KEY).any():
        raise ValueError('Duplicate event/pair keys')
    expected = pd.MultiIndex.from_frame(reference[KEY])
    actual = pd.MultiIndex.from_frame(prediction[KEY])
    if len(expected) != len(actual) or len(expected.difference(actual)) or len(actual.difference(expected)):
        raise ValueError('Prediction event/pair keys do not match the required population')
    same_order = bool(expected.equals(actual))
    return prediction.set_index(KEY).reindex(expected).reset_index(), same_order


def integrated_noise_variance(rho,sigma,n_steps,dt=.1,initial='stationary'):
    """Variance of dt*sum xi over n steps WITHOUT car-following feedback or speed floor."""
    if abs(rho) >= 1 or sigma < 0 or n_steps < 0 or initial not in ('stationary','zero'):
        raise ValueError('Invalid AR1 variance arguments')
    n = int(n_steps)
    lags = np.arange(1,n,dtype=float)
    variance = sigma*sigma*dt*dt*(n+2*np.sum((n-lags)*rho**lags))
    if initial == 'zero':
        variance -= sigma*sigma*dt*dt*np.sum(rho**np.arange(n))**2
    return float(max(variance,0.))


def aggregation_audit(reference, seed_predictions, stored):
    aligned, order_checks = [], []
    for frame in seed_predictions:
        p,same = align_predictions(reference,frame)
        aligned.append(p)
        order_checks.append(same)
    saved,_ = align_predictions(reference,stored)
    values = np.stack([p.D_hat.to_numpy(float) for p in aligned])
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite registered stochastic prediction; aggregate cannot be verified')
    mean,sd = values.mean(0),values.std(0,ddof=1)
    error = float(np.max(abs(mean-saved.D_hat.to_numpy(float))))
    result = {'all_seed_key_sets_match':True,'all_seed_original_orders_match':all(order_checks),
              'n_seeds':len(aligned),'stored_mean_max_abs_error':error,
              'stored_mean_matches':bool(error < 2e-8),
              'mean_definition':'arithmetic mean of separately measured D across seeds'}
    if 'D_hat_seed_sd' in saved:
        result['stored_seed_sd_max_abs_error'] = float(np.max(abs(sd-saved.D_hat_seed_sd.to_numpy(float))))
    return result,mean,sd


def distribution(x):
    x = np.asarray(x,dtype=float)
    return {'min':float(x.min()),'max':float(x.max()),'range':float(np.ptp(x)),
            'mean':float(x.mean()),'sd':float(x.std()),'p10':float(np.quantile(x,.1)),
            'p90':float(np.quantile(x,.9)),'iqr':float(np.quantile(x,.75)-np.quantile(x,.25))}


def ranking_comparison(truth,deterministic,stochastic):
    y,d,s = map(np.asarray,(truth,deterministic,stochastic))
    a,b = np.triu_indices(len(y),1)
    dy,dd,ds = y[a]-y[b],d[a]-d[b],s[a]-s[b]
    valid = (dy != 0) & (dd != 0) & (ds != 0)
    dc,sc = dy*dd > 0,dy*ds > 0
    return {'n_pairwise_comparisons':int(valid.sum()),
            'deterministic_discordant':int((valid & ~dc).sum()),
            'stochastic_discordant':int((valid & ~sc).sum()),
            'deterministic_correct_became_inverted':int((valid & dc & ~sc).sum()),
            'deterministic_inverted_became_correct':int((valid & ~dc & sc).sum()),
            'rank_reversed_vs_deterministic':int((valid & (dd*ds < 0)).sum())}


def summarize_groups(events,predictions):
    result = {}
    groups = [('overall',np.ones(len(events),dtype=bool))]
    groups += [(typ,events.controller_type.eq(typ).to_numpy()) for typ in TYPES]
    truth = events.D.to_numpy(float)
    for name,mask in groups:
        if not mask.any():
            continue
        y = truth[mask]
        block = {'n_pairs':int(mask.sum()),'measured':distribution(y)}
        for label,values in predictions.items():
            x = np.asarray(values)[mask]
            block[label] = {'spearman':spearman(x,y),'mae':float(np.mean(abs(x-y))),
                            'signed_bias':float(np.mean(x-y)),**distribution(x)}
        if 'deterministic_idm' in predictions and 'registered_20seed_mean' in predictions:
            d,s = np.asarray(predictions['deterministic_idm'])[mask],np.asarray(predictions['registered_20seed_mean'])[mask]
            block['rank_audit'] = ranking_comparison(y,d,s)
            block['stochastic_minus_deterministic'] = distribution(s-d)
        result[name] = block
    return result


def replay_zero_initial(model,pairs,events,residuals,seed):
    """Paired sensitivity: consume the same initial normals but set xi0=0; future draws unchanged."""
    frames = [event_series(pairs,ev) for _,ev in events.iterrows()]
    n,length = len(frames),max(map(len,frames))
    vl,xl = np.zeros((n,length),np.float32),np.zeros((n,length),np.float32)
    for j,f in enumerate(frames):
        vl[j,:len(f)],xl[j,:len(f)] = f.v_lead,f.x_lead
        vl[j,len(f):],xl[j,len(f):] = f.v_lead.iloc[-1],f.x_lead.iloc[-1]
    c = torch.tensor([TYPES.index(str(e.controller_type)) for _,e in events.iterrows()])
    v = torch.tensor([f.v.iloc[0] for f in frames],dtype=torch.float32)
    pos = torch.tensor([f.x_lead.iloc[0]-f.gap.iloc[0] for f in frames],dtype=torch.float32)
    vl,xl = torch.as_tensor(vl),torch.as_tensor(xl)
    history = torch.empty((n,length))
    history[:,0] = v
    rho = np.array([residuals[str(e.controller_type)]['rho'] for _,e in events.iterrows()])
    sigma = np.array([residuals[str(e.controller_type)]['sigma'] for _,e in events.iterrows()])
    rng = np.random.default_rng(seed)
    rng.normal(size=n)  # consume stationary initial draw, retaining matched future innovations
    xi = np.zeros(n)
    with torch.no_grad():
        for k in range(length-1):
            x = torch.stack((xl[:,k]-pos,vl[:,k]-v,v),dim=1)
            a = model(x,c)+torch.as_tensor(xi,dtype=torch.float32)
            xi = rho*xi+sigma*np.sqrt(1-rho*rho)*rng.normal(size=n)
            v = torch.clamp_min(v+.1*a,0)
            pos = pos+.1*v
            history[:,k+1] = v
    hist = history.numpy()
    return np.array([measured_prediction(hist[j,:len(f)],f.t.to_numpy(float),events.iloc[j])[0]
                     for j,f in enumerate(frames)])


def run_diagnostic(data=None,idm_dir=None,ar1_dir=None,out_dir=None,extra_seeds=0):
    if not 0 <= extra_seeds <= 100:
        raise ValueError('Supplementary extra-seeds must be between0 and100')
    torch.set_num_threads(1)
    data = data or load_learning_data()
    base = repo_root()/'Results/runs'
    idm_dir = Path(idm_dir or base/'baseline3_idm')
    ar1_dir = Path(ar1_dir or base/'baseline4_idm_ar1')
    out = Path(out_dir or repo_root()/'Results/diagnostics/ar1')
    out.mkdir(parents=True,exist_ok=True)
    begin = time.perf_counter()
    events = data['events']
    events = events[(events.split == 'test') & events.scored.astype(bool) & events.D.notna()].reset_index(drop=True)
    residuals = json.loads((ar1_dir/'residuals.json').read_text())
    fitted = json.loads((idm_dir/'fit.json').read_text())
    model = IDM(fitted).cpu().eval()
    seeds = [pd.read_json(ar1_dir/f'predictions_seed{s}.json') for s in range(20)]
    saved = pd.read_json(ar1_dir/'predictions.json')
    aggregate,mean,sd = aggregation_audit(events,seeds,saved)
    det,_ = align_predictions(events,pd.read_json(idm_dir/'predictions.json'))
    validate_scalar()
    parameters = {}
    for typ in TYPES:
        p = residuals[typ]
        rho,sigma = p['rho'],p['sigma']
        innovation = sigma*math.sqrt(1-rho*rho)
        f = data['pairs']
        f = f[(f.registered_split == 'train') & (f.controller_type == typ)]
        nll = 0.
        dense_error = 0.
        for j,(_,g) in enumerate(f.groupby('chunk_id',observed=True)):
            g = g.sort_values('t')
            v = g.v.to_numpy(float)
            a = idm_recorded(g,fitted[typ]['parameters'])
            value = kalman_scalar(v,a,rho,sigma)
            nll += value
            if j < 2:
                dense_error = max(dense_error,abs(value-kalman_nll(v,a,rho,sigma)))
        parameters[typ] = {'rho':rho,'sigma_stationary_mps2':sigma,
            'innovation_sd_recomputed':innovation,'innovation_sd_saved':p['sigma_innovation'],
            'innovation_sd_matches':bool(np.isclose(innovation,p['sigma_innovation'],atol=1e-12)),
            'rho_efolding_seconds':float(-.1/np.log(rho)) if rho > 0 else 0.,
            'saved_training_nll':p['nll'],'recomputed_training_nll':float(nll),
            'training_nll_abs_error':abs(nll-p['nll']), 'dense_scalar_max_abs_error':dense_error,
            'initial_covariance':{'Pvv':.02**2,'Pxi_xi':sigma*sigma,'P_v_xi':0.},
            'uncontrolled_integrated_velocity_noise_sd':{str(t):math.sqrt(integrated_noise_variance(rho,sigma,round(t/.1))) for t in (1,5,60)}}
    sums,zero,rerun_d = None,[],[]
    state_errors = {'initial_speed_max_abs_error':0.,'initial_gap_max_abs_error':0.,
                    'recorded_leader_max_abs_error':0.,'recorded_time_max_abs_error':0.}
    per_seed_diff = []
    all_seed_arrays = []
    for seed in range(20+extra_seeds):
        p,tr = replay_events(model,data['pairs'],events,noise=residuals,seed=seed,return_trajectories=True)
        p,_ = align_predictions(events,p)
        if p.failed.any():
            raise ValueError('Rerun contains failed pairs; no complete-case substitution')
        values = p.D_hat.to_numpy(float)
        all_seed_arrays.append(values)
        if seed >= 20:
            continue
        registered,_ = align_predictions(events,seeds[seed])
        per_seed_diff.append(float(np.max(abs(values-registered.D_hat.to_numpy(float)))))
        rerun_d.append(values)
        zero.append(replay_zero_initial(model,data['pairs'],events,residuals,seed))
        if sums is None:
            sums = [np.zeros(len(t['predicted_v'])) for t in tr]
        for j,t in enumerate(tr):
            if (t['event_id'],t['pair_id']) != tuple(events.iloc[j][KEY]):
                raise ValueError('Trajectory key order is inconsistent with event order')
            sums[j] += np.asarray(t['predicted_v'])
            if seed == 0:
                f = event_series(data['pairs'],events.iloc[j])
                state_errors['initial_speed_max_abs_error'] = max(state_errors['initial_speed_max_abs_error'],abs(t['predicted_v'][0]-f.v.iloc[0]))
                state_errors['initial_gap_max_abs_error'] = max(state_errors['initial_gap_max_abs_error'],abs(t['predicted_gap'][0]-f.gap.iloc[0]))
                state_errors['recorded_leader_max_abs_error'] = max(state_errors['recorded_leader_max_abs_error'],float(np.max(abs(np.asarray(t['leader_v'])-f.v_lead.to_numpy()))))
                state_errors['recorded_time_max_abs_error'] = max(state_errors['recorded_time_max_abs_error'],float(np.max(abs(np.asarray(t['t'])-f.t.to_numpy()))))
        print(json.dumps({'diagnostic_seed':seed,'max_saved_D_difference':per_seed_diff[-1]}),flush=True)
    dip_of_mean = []
    for j,series in enumerate(sums):
        f = event_series(data['pairs'],events.iloc[j])
        dip_of_mean.append(measured_prediction(series/20,f.t.to_numpy(float),events.iloc[j])[0])
    dip_of_mean = np.array(dip_of_mean)
    zero_mean = np.mean(zero,axis=0)
    predictions = {'deterministic_idm':det.D_hat.to_numpy(float),'registered_20seed_mean':mean,
                   'zero_initial_residual_20seed_mean':zero_mean,
                   'dip_of_20seed_mean_speed_not_registered':dip_of_mean}
    if extra_seeds:
        predictions[f'supplementary_{20+extra_seeds}seed_mean'] = np.mean(all_seed_arrays,axis=0)
    groups = summarize_groups(events,predictions)
    truth = events.D.to_numpy(float)
    mc = {'mean_pairwise_standard_error_of_20seed_mean':float(np.mean(sd/np.sqrt(20))),
          'max_pairwise_standard_error_of_20seed_mean':float(np.max(sd/np.sqrt(20))),
          'mean_D_minus_D_of_mean_speed':distribution(mean-dip_of_mean),
          'zero_initialization_minus_stationary':distribution(zero_mean-mean),
          'registered_20seed_subset_spearman':float(groups['overall']['registered_20seed_mean']['spearman']),
          'individual_seed_spearman':[spearman(v,truth) for v in np.asarray(rerun_d)],
          'supplementary_extra_seeds':extra_seeds}
    pairs = events[KEY+['controller_type','D','lead_depth','t_fall','foll_search_end']].copy()
    for name,v in predictions.items():
        pairs[name] = v
    pairs['registered_seed_sd'] = sd
    pairs['registered_MC_standard_error'] = sd/np.sqrt(20)
    pairs['rank_change_vs_deterministic'] = pd.Series(mean).rank()-pd.Series(predictions['deterministic_idm']).rank()
    pairs.to_json(out/'pairs.json',orient='records',indent=2)
    pairs.loc[pairs.rank_change_vs_deterministic.abs().sort_values(ascending=False).index[:20]].to_json(out/'largest_rank_changes.json',orient='records',indent=2)
    summary = {'analysis':'supplementary diagnostic, registered baseline unchanged','aggregation':aggregate,
        'parameters_and_kalman_audit':parameters,'initialization_and_recorded_leader_audit':state_errors,
        'rerun_saved_perseed_max_abs_error':max(per_seed_diff),'groups':groups,'monte_carlo':mc,
        'runtime_seconds':time.perf_counter()-begin,
        'interpretation_limits':['Low MAE and rank correlation measure different properties.',
            'Mean of individual trajectory minima differs from minimum of mean trajectory.',
            'Uncontrolled integrated-noise SD excludes drift feedback and is not an actual rollout prediction.',
            'Zero initialization and extra seeds are supplementary; registered20-seed result is unchanged.']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({'out_dir':str(out),'groups':groups,'aggregation':aggregate}),flush=True)
    return summary,out


def run_mc_supplement(data=None,idm_dir=None,ar1_dir=None,out_dir=None,extra_seeds=80):
    """Reuse registered seeds0..19, append80 independent seeds, keep original result untouched."""
    if not 1 <= extra_seeds <= 100:
        raise ValueError('Require1..100 supplementary seeds')
    torch.set_num_threads(1)
    data = data or load_learning_data()
    root = repo_root()
    idm_dir = Path(idm_dir or root/'Results/runs/baseline3_idm')
    ar1_dir = Path(ar1_dir or root/'Results/runs/baseline4_idm_ar1')
    out = Path(out_dir or root/'Results/diagnostics/ar1')/'mc_supplement'
    out.mkdir(parents=True,exist_ok=True)
    events = data['events']
    events = events[(events.split == 'test') & events.scored.astype(bool) & events.D.notna()].reset_index(drop=True)
    residuals = json.loads((ar1_dir/'residuals.json').read_text())
    model = IDM(json.loads((idm_dir/'fit.json').read_text())).cpu().eval()
    det,_ = align_predictions(events,pd.read_json(idm_dir/'predictions.json'))
    values = []
    begin = time.perf_counter()
    for seed in range(20+extra_seeds):
        cache = ar1_dir/f'predictions_seed{seed}.json' if seed < 20 else out/f'predictions_seed{seed}.json'
        if cache.exists():
            frame = pd.read_json(cache)
        else:
            frame = replay_events(model,data['pairs'],events,noise=residuals,seed=seed)
            frame.to_json(cache,orient='records',indent=2)
        p,_ = align_predictions(events,frame)
        if not np.isfinite(p.D_hat).all():
            raise ValueError('Supplementary simulation failed; no complete-case substitution')
        values.append(p.D_hat.to_numpy(float))
        if seed >= 20:
            print(json.dumps({'supplementary_seed':seed,'status':'complete'}),flush=True)
    values = np.stack(values)
    budgets = sorted(set([n for n in (20,40,60,80,100) if n <= len(values)]+[len(values)]))
    nested = {}
    for n in budgets:
        means = values[:n].mean(0)
        groups = summarize_groups(events,{'deterministic_idm':det.D_hat.to_numpy(float),
                                         'registered_20seed_mean':means})
        for typ,block in groups.items():
            mask = np.ones(len(events),bool) if typ == 'overall' else events.controller_type.eq(typ).to_numpy()
            standard_errors = values[:n,mask].std(0,ddof=1)/np.sqrt(n)
            block['mean_pair_MC_standard_error'] = float(standard_errors.mean())
            block['max_pair_MC_standard_error'] = float(standard_errors.max())
            block['prediction_label'] = 'registered mean(D)' if n == 20 else f'supplementary mean(D), first{n} seeds'
        nested[str(n)] = groups
    blocks = {}
    for start in range(0,len(values)-19,20):
        block_mean = values[start:start+20].mean(0)
        blocks[f'{start}..{start+19}'] = summarize_groups(events,{'mean_D':block_mean})
    rng = np.random.default_rng(763)
    mc20,mcfull = [],[]
    truth = events.D.to_numpy(float)
    for _ in range(1000):
        mc20.append(spearman(values[rng.integers(len(values),size=20)].mean(0),truth))
        mcfull.append(spearman(values[rng.integers(len(values),size=len(values))].mean(0),truth))
    uncertainty = {'kind':'seed-resampling Monte Carlo uncertainty conditional on these test pairs; NOT event-bootstrap inferential CI',
        'twenty_seed_spearman_percentiles':np.quantile(mc20,[.025,.5,.975]).tolist(),
        'full_seed_spearman_percentiles':np.quantile(mcfull,[.025,.5,.975]).tolist(),
        'n_seed_resamples':1000}
    output = events[KEY+['controller_type','D']].copy()
    for n in budgets:
        output[f'mean_D_{n}seeds'] = values[:n].mean(0)
        output[f'MC_standard_error_{n}seeds'] = values[:n].std(0,ddof=1)/np.sqrt(n)
    output.to_json(out/'predictions_nested.json',orient='records',indent=2)
    summary = {'analysis':'supplementary Monte Carlo seed sensitivity; registered20-seed baseline unchanged',
        'seeds':list(range(len(values))),'nested_budgets':nested,'independent_20seed_blocks':blocks,
        'MC_uncertainty':uncertainty,'runtime_seconds':time.perf_counter()-begin,
        'all_keys_checked':True,'torch':torch.__version__}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({'supplementary_output':str(out),'MC_uncertainty':uncertainty}),flush=True)
    return summary,out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--idm-dir')
    p.add_argument('--ar1-dir')
    p.add_argument('--out-dir')
    p.add_argument('--extra-seeds',type=int,default=0)
    p.add_argument('--mc-only',action='store_true')
    a = p.parse_args()
    if a.mc_only:
        run_mc_supplement(idm_dir=a.idm_dir,ar1_dir=a.ar1_dir,out_dir=a.out_dir,extra_seeds=a.extra_seeds or 80)
    else:
        run_diagnostic(idm_dir=a.idm_dir,ar1_dir=a.ar1_dir,out_dir=a.out_dir,extra_seeds=a.extra_seeds)


if __name__ == '__main__':
    main()
