"""Deterministic experiment workers; no language-model orchestration per run."""
import argparse
import json
import time
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq
from phantomjam.config import repo_root,load_config
from phantomjam.training import train,load_model
from phantomjam.learn_data import load_learning_data,TYPES
from phantomjam.assess import assess
from phantomjam.replay import replay_events
from phantomjam.models import derivatives


def stability_curves(model,data):
    rows=[];frame=data['train']['frame']
    for c,name in enumerate(TYPES):
        f=frame[frame.controller_type==name]
        for low in np.arange(2,36,2):
            band=f[(f.v>=low)&(f.v<low+2)]
            row={'controller':name,'speed':float(low+1),'n':len(band),'supported':False}
            if len(band)<600:
                row['reason']='sparse speed bin (<600 training rows)';rows.append(row);continue
            v=float(low+1);smin=float(band.gap.min());smax=float(band.gap.max())
            def fun(s):
                with torch.no_grad():return float(model(torch.tensor([[s,0.,v]]),torch.tensor([c])))
            if fun(smin)*fun(smax)>0:
                row.update(reason='no equilibrium root in supported gap band',gap_min=smin,gap_max=smax)
            else:
                s=brentq(fun,smin,smax,xtol=1e-5)
                g=derivatives(model,torch.tensor([[s,0.,v]]),torch.tensor([c]))[0].numpy()
                fs,fdv,fv=map(float,g)
                row.update(supported=True,gap=s,fs=fs,fdv=fdv,fv=fv,margin=.5*fv*fv-fdv*fv-fs)
            rows.append(row)
    return rows


def evaluate_run(model,data,path,full=True):
    path.mkdir(parents=True,exist_ok=True)
    device=next(model.parameters()).device
    sums={name:[0.,0] for name in TYPES}
    with torch.no_grad():
        for start in range(0,len(data['test']['x']),8192):
            x=torch.tensor(data['test']['x'][start:start+8192],device=device)
            y=torch.tensor(data['test']['y'][start:start+8192],device=device)
            c=torch.tensor(data['test']['c'][start:start+8192],device=device)
            error=(model(x,c)-y).square()
            for i,name in enumerate(TYPES):
                select=c==i;sums[name][0]+=float(error[select].sum());sums[name][1]+=int(select.sum())
    model=model.cpu();torch.set_num_threads(1)
    out=path/'evaluation'
    if full:
        assess(model,data,out)
    else:
        out.mkdir(exist_ok=True)
        e=data['events'];test=e[e.split=='test']
        pred=replay_events(model,data['pairs'],test)
        pred.to_json(out/'predictions.json',orient='records',indent=2)
    curves=stability_curves(model,data)
    (out/'stability.json').write_text(json.dumps(curves,indent=2))
    acc={name:{'n':n,'mse':total/n,'rmse':float(np.sqrt(total/n))} for name,(total,n) in sums.items() if n}
    total=sum(s[0] for s in sums.values());n=sum(s[1] for s in sums.values())
    acc['overall']={'n':n,'mse':total/n,'rmse':float(np.sqrt(total/n))}
    (out/'acceleration.json').write_text(json.dumps(acc,indent=2))
    pred=pd.read_json(out/'predictions.json')
    test=data['events'].query("split == 'test'")
    joined=test.merge(pred,on=['event_id','pair_id'])
    grow=joined[(joined.controller_type=='ACC-min')&(joined.label_105==1)]
    assert len(grow)==54,len(grow)
    failed=int(grow.failed.sum())
    fsr=None if failed else float((grow.D_hat<1).mean())
    result={'n_growing_acc_min':54,'n_failed':failed,'false_stability_rate':fsr,
        'signed_amplification_bias':float((joined.D_hat-joined.D).mean()),
        'amplification_mae':float((joined.D_hat-joined.D).abs().mean()),
        'speed_rmse':float(pred.speed_rmse.mean()),'gap_rmse':float(pred.gap_rmse.mean()),
        'n_collisions':int(pred.non_positive_gap.sum()),'n_predictions':len(pred)}
    (out/'audit.json').write_text(json.dumps(result,indent=2))
    return result


def rollout_health(model,data):
    # Fixed 60-second windows from test chunks, no outcome-based selection.
    rows=[]
    for key,f in data['test']['frame'].groupby(['run_id','position'],observed=True):
        f=f.sort_values('t');start=float(f.t.iloc[0]);end=start+60.
        boundaries=np.r_[0,np.flatnonzero(np.diff(f.t.to_numpy())>.10001)+1,len(f)]
        for a,b in zip(boundaries[:-1],boundaries[1:]):
            segment=f.iloc[a:b]
            for offset in range(0,len(segment)-600,600):
                start=float(segment.t.iloc[offset]);end=start+60.
                ident=f'{key}-{a}-{offset}'
                rows.append({'event_id':ident,'pair_id':ident,'run_id':f.run_id.iloc[0],
                  'position':int(f.position.iloc[0]),'controller_type':f.controller_type.iloc[0],
                  'window_start':start,'t_fall':start+5.,'t_arr3':start+6.,'foll_search_end':end,'lead_depth':1.})
    if not rows:return {'n_windows':0,'status':'no full 60-second chunk windows'}
    pred=replay_events(model.cpu(),data['pairs'],pd.DataFrame(rows))
    return {'n_windows':len(pred),'n_failed':int(pred.failed.sum()),
      'completion_rate':float((~pred.failed).mean()),'n_non_positive_gap':int(pred.non_positive_gap.sum()),
      'collision_free_completion_rate':float((~pred.failed & ~pred.non_positive_gap).mean()),
      'n_failure_and_collision':int((pred.failed & pred.non_positive_gap).sum()),
      'speed_rmse':float(pred.speed_rmse.mean()),'gap_rmse':float(pred.gap_rmse.mean()),
      'interpretation':'numerical health and trajectory error, not mathematical string stability'}


def worker(seed_list,grid=True,pilot=False):
    data=load_learning_data();cfg=load_config('Configs/training.toml')
    for seed in seed_list:
        runs=[('zero',0.)]
        if grid:runs += [(mode,eta) for eta in cfg['noise_percent'] if eta for mode in ('plain','corrected','partial')]
        if pilot:runs=[('plain',5.),('corrected',5.)]
        for mode,eta in runs:
            name=f'monotonic_{mode}_eta{eta:g}_seed{seed}'
            path=repo_root()/'Results/runs'/name
            manifest_file=path/'manifest.json'
            old=json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
            if (path/'evaluation/audit.json').exists() and old.get('fixed_budget') and old.get('epochs_completed')==cfg['epochs'] and (path/'final_epoch/evaluation/audit.json').exists():continue
            if old and not old.get('fixed_budget'):
                preserved=repo_root()/'Results/pilot_early_stopping'/name
                if not preserved.exists():shutil.copytree(path,preserved)
            tick=time.perf_counter()
            model,path=train(mode,eta,seed,data=data,fixed_budget=True)
            result=evaluate_run(model,data,path,full=(mode=='zero'))
            final_model,_=load_model(path/'last.pt')
            evaluate_run(final_model,data,path/'final_epoch',full=False)
            if mode=='zero':
                (path/'evaluation/health_60s.json').write_text(json.dumps(rollout_health(model,data),indent=2))
            print(json.dumps({'run':name,'seconds_total':time.perf_counter()-tick,**result}),flush=True)
    aggregate()


def aggregate():
    rows=[]
    for path in (repo_root()/'Results/runs').glob('monotonic_*/manifest.json'):
        audit=path.parent/'evaluation/audit.json'
        if audit.exists():
            m=json.loads(path.read_text());rows.append({**{k:m[k] for k in ('mode','eta_percent','seed','runtime_seconds','best_val_mse')},**json.loads(audit.read_text()),'path':str(path.parent),
                'budget_compliant':bool(m.get('fixed_budget') and m.get('epochs_completed')==100),
                'epochs_completed':m.get('epochs_completed'),'steps_per_epoch':m.get('steps_per_epoch'),
                'final_epoch_sensitivity':json.loads((path.parent/'final_epoch/evaluation/audit.json').read_text()) if (path.parent/'final_epoch/evaluation/audit.json').exists() else None})
    out=repo_root()/'Results/learned';out.mkdir(exist_ok=True)
    (out/'runs.json').write_text(json.dumps(rows,indent=2))
    conditions=[]
    for seed in range(5):
        rs=[r for r in rows if r['seed']==seed and r['budget_compliant']]
        corrected=[r for r in rs if r['mode']=='corrected' and r['eta_percent'] in (3.5,5,7)]
        plain=[r for r in rs if r['mode']=='plain' and r['eta_percent']==10]
        complete=len(corrected)==3 and len(plain)==1 and all(r['false_stability_rate'] is not None for r in corrected+plain)
        ok=any(r['false_stability_rate']>.5 for r in corrected) and plain[0]['false_stability_rate']<.2 if complete else None
        conditions.append({'seed':seed,'complete':complete,'both_conditions':ok})
    complete=all(c['complete'] for c in conditions) and len(rows)==95 and all(r['budget_compliant'] for r in rows)
    by_eta={}
    for eta in (3.5,5.,7.):
        successes=[]
        for seed in range(5):
            cor=[r for r in rows if r['seed']==seed and r['mode']=='corrected' and r['eta_percent']==eta and r['budget_compliant']]
            pla=[r for r in rows if r['seed']==seed and r['mode']=='plain' and r['eta_percent']==10 and r['budget_compliant']]
            if cor and pla and cor[0]['false_stability_rate'] is not None and pla[0]['false_stability_rate'] is not None:
                if cor[0]['false_stability_rate']>.5 and pla[0]['false_stability_rate']<.2:successes.append(seed)
        by_eta[str(eta)]={'successful_seeds':successes,'n':len(successes)}
    result={'analysis':'amended analysis (3)','registered_runs_expected':95,
        'runs_completed':len(rows),'conditions_by_seed':conditions,
        'success_by_common_eta':by_eta,
        'pass2':max(d['n'] for d in by_eta.values())>=3 if complete else None,
        'status':'complete' if complete else 'incomplete; budget compliance required for all95',
        'n_equal_budget_completed':sum(r['budget_compliant'] for r in rows),
        'partial_alpha':.5,'partial_status':'exploratory preselected alpha, not test-tuned'}
    final_by_eta={}
    for eta in (3.5,5.,7.):
        good=[]
        for seed in range(5):
            cc=[r for r in rows if r['seed']==seed and r['mode']=='corrected' and r['eta_percent']==eta]
            pp=[r for r in rows if r['seed']==seed and r['mode']=='plain' and r['eta_percent']==10]
            if cc and pp:
                cf=(cc[0].get('final_epoch_sensitivity') or {}).get('false_stability_rate')
                pf=(pp[0].get('final_epoch_sensitivity') or {}).get('false_stability_rate')
                if cf is not None and pf is not None and cf>.5 and pf<.2:good.append(seed)
        final_by_eta[str(eta)]={'successful_seeds':good,'n':len(good)}
    sensitivity_complete=complete and all(r.get('final_epoch_sensitivity') is not None for r in rows)
    result['final_epoch_sensitivity']={'role':'supplementary fixed-final checkpoint; never replaces primary validation selection',
      'complete':sensitivity_complete,'success_by_common_eta':final_by_eta,
      'pass2':max(d['n'] for d in final_by_eta.values())>=3 if sensitivity_complete else None}
    (out/'pass2.json').write_text(json.dumps(result,indent=2))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',default='0');p.add_argument('--zero-only',action='store_true')
    p.add_argument('--pilot',action='store_true');p.add_argument('--aggregate',action='store_true')
    a=p.parse_args()
    if a.aggregate:print(json.dumps(aggregate(),indent=2))
    else:worker([int(s) for s in a.seeds.split(',')],not a.zero_only,a.pilot)


if __name__=='__main__':main()
