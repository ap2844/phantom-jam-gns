"""Final evidence aggregation, shared baseline comparisons and historical replay."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
from phantomjam.config import repo_root
from phantomjam.learn_data import load_learning_data
from phantomjam.training import load_model
from phantomjam.experiment import aggregate,evaluate_run,rollout_health
from phantomjam.assess import assess,score_available,fit_simple_baselines,predict_simple_baselines
from phantomjam.replay import replay_events
from phantomjam.baseline3_idm import IDM
from phantomjam.evaluate import pass1_v2,score


BASELINES={'baseline3_idm':'baseline3_idm','baseline4_idm_ar1':'baseline4_idm_ar1',
           'baseline5_cf_stability_mlp':'baseline5_cf_stability_mlp'}


def historical(data):
    root=repo_root();out=root/'Results/learned/historical';out.mkdir(parents=True,exist_ok=True)
    base=root/'Results/runs'
    idm=IDM(json.loads((base/'baseline3_idm/fit.json').read_text()))
    mlp,_=load_model(base/'baseline5_cf_stability_mlp/best.pt')
    residuals=json.loads((base/'baseline4_idm_ar1/residuals.json').read_text())
    for version in (1,2,3):
        module='events' if version==1 else f'events_v{version}'
        log=out/f'rebuild_v{version}.log'
        with log.open('w') as stream:
            subprocess.run([sys.executable,'-m',f'phantomjam.{module}','--campaign','astazero'],stdout=stream,stderr=subprocess.STDOUT,check=True)
        suffix='' if version==1 else f'_v{version}'
        events=pd.read_parquet(root/f'Data/processed/astazero/events{suffix}.parquet')
        test=events[events.split=='test']
        dest=out/f'v{version}';dest.mkdir(exist_ok=True)
        predictions=predict_simple_baselines(test,fit_simple_baselines(events))
        predictions['baseline3_idm']=replay_events(idm,data['pairs'],test,version=version)
        predictions['baseline5_cf_stability_mlp']=replay_events(mlp,data['pairs'],test,version=version)
        stoch=[replay_events(idm,data['pairs'],test,version=version,noise=residuals,seed=i) for i in range(20)]
        p=stoch[0].copy();p['D_hat']=np.stack([q.D_hat for q in stoch]).mean(0)
        p['failed']=np.stack([q.failed for q in stoch]).any(0)
        predictions['baseline4_idm_ar1']=p
        baseline_scores={};summary={}
        for name,p in predictions.items():
            p.to_json(dest/f'{name}_predictions.json',orient='records',indent=2)
            summary[name],table=score_available(p,test)
            if table is not None:baseline_scores[name]=table
        for seed in range(5):
            m,_=load_model(base/f'monotonic_zero_eta0_seed{seed}/best.pt')
            p=replay_events(m,data['pairs'],test,version=version)
            p.to_json(dest/f'zero_seed{seed}_predictions.json',orient='records',indent=2)
            summary[f'zero_seed{seed}'],table=score_available(p,test)
            if version==1:
                # Registered v1 AUROC cannot be judged when there are no dying test pairs.
                auc=score(p,test)
                summary[f'zero_seed{seed}']['registered_auroc_analysis']=auc.to_dict(orient='records')
                summary[f'zero_seed{seed}']['verdict']='not evaluable: frozen v1 test has zero dying pairs'
            elif table is not None and len(baseline_scores)==5:
                summary[f'zero_seed{seed}']['pass1']=pass1_v2(table,baseline_scores)
        summary['analysis']='registered' if version==1 else 'amended analysis' if version==2 else 'amended analysis (2)'
        if version==3 and 'lower_before_cap' in test:
            clean=test[~test.lower_before_cap.astype(bool)]
            summary['W1_sensitivity']={}
            for name,p in predictions.items():
                summary['W1_sensitivity'][name],_=score_available(p,clean)
            for seed in range(5):
                p=pd.read_json(dest/f'zero_seed{seed}_predictions.json')
                summary['W1_sensitivity'][f'zero_seed{seed}'],_=score_available(p,clean)
        (dest/'evaluation.json').write_text(json.dumps(summary,indent=2,default=str))
        print(f'Historical v{version} evaluated',flush=True)


def finalize(include_historical=False, source='Results/runs_fixed_budget',
            baseline_root='Results/runs', skip_joint=False):
    """Score Pass 1 and the equal-budget Pass 2 grid.

    ``source`` defaults to the repaired fixed-budget root, because
    Docs/implementation_audit.md makes it the final controlled experiment and the
    preserved pilots do not satisfy the 100-epoch budget. Pass 2 is aggregated only
    from ``phantomjam.fixed_budget.aggregate``; a pilot-derived verdict is never written.
    Baselines are always read from ``baseline_root`` (the preserved HPC artifacts).
    """
    torch.set_num_threads(1)
    root=repo_root();base=root/source;baseline_base=root/baseline_root
    out=root/'Results/learned';out.mkdir(exist_ok=True)
    data=load_learning_data()
    extras={}
    for name,directory in BASELINES.items():
        p=baseline_base/directory/'predictions.json'
        if p.exists():extras[name]=pd.read_json(p)
    summaries=[]
    for seed in range(5):
        path=base/f'monotonic_zero_eta0_seed{seed}'
        m,ck=load_model(path/'best.pt')
        evaluate_run(m,data,path,full=False)
        result=assess(m,data,path/'evaluation',extra_predictions=extras)
        (path/'evaluation/health_60s.json').write_text(json.dumps(rollout_health(m,data),indent=2))
        jr=path/'evaluation/joint_residual.json'
        if not skip_joint and not jr.exists():
            try:
                from phantomjam.joint_residual import fit_joint_residual
                fit_joint_residual(data,m,jr)
            except Exception as exc:
                print(json.dumps({'seed':seed,'joint_residual_error':str(exc)[:200]}),flush=True)
        overall=next(s for s in result['model'].get('scores',[]) if s.get('group')=='overall')
        summaries.append({'seed':seed,**overall,'pass1':result['pass1'],
          'n_failed':result['n_failed'],'n_non_positive_gap':result['n_non_positive_gap']})
        print(json.dumps({'seed':seed,'spearman':overall['spearman'],'pass1':result['pass1']},default=str),flush=True)
    (out/'pass1.json').write_text(json.dumps(summaries,indent=2,default=str))
    # One descriptive real example, selected by a fixed median-error rule, not treatment outcomes.
    path=base/'monotonic_zero_eta0_seed0'
    p=pd.read_json(path/'evaluation/predictions.json')
    joined=data['events'].query("split == 'test'").merge(p,on=['event_id','pair_id'])
    joined=joined[np.isfinite(joined.D_hat)].copy();joined['abs_error']=(joined.D_hat-joined.D).abs()
    joined=joined.sort_values(['abs_error','event_id','pair_id'],kind='stable')
    selected=joined.iloc[(len(joined)-1)//2]
    one=data['events'][(data['events'].event_id==selected.event_id)&(data['events'].pair_id==selected.pair_id)]
    examples={}
    for mode in ('zero','plain','corrected','partial'):
        m,_=load_model(base/f'monotonic_{mode}_eta{0 if mode=="zero" else 5}_seed0/best.pt')
        _,tr=replay_events(m,data['pairs'],one,return_trajectories=True)
        examples[mode]=tr[0]
    (out/'example_trajectories.json').write_text(json.dumps({'selection_rule':'lower median zero-control absolute D error, ties event/pair; other arms all5percentseed0','trajectories':examples},indent=2))
    from phantomjam.fixed_budget import aggregate as aggregate_fixed_budget
    p2=aggregate_fixed_budget()
    lines=['# Person2 executed results - amended analysis (3)',
      '', '| Seed | Spearman | 95% whole-event interval | D MAE | Pass1 |',
      '| --- | ---: | --- | ---: | --- |']
    for s in summaries:
        lines.append(f"| {s['seed']} | {s['spearman']:.4f} | [{s['spearman_lo']:.4f}, {s['spearman_hi']:.4f}] | {s['mae']:.4f} | {s['pass1'].get('passed')} |")
    lines+=['',f"Spearman across seeds: mean {np.mean([s['spearman'] for s in summaries]):.4f}, SD {np.std([s['spearman'] for s in summaries],ddof=1):.4f}.",
      f"Equal-budget audit: {p2['n_equal_budget_completed']}/95 models; primary Pass2={p2['pass2']}; fixed-final sensitivity={p2['final_epoch_sensitivity']['pass2']}.",
      '','Primary metrics include all84frozen pairs. No primary AUROC is reported. Pass2 population54growingACC-min pairs.',
      'First-epoch validation selection, model mismatch, absent equilibria and non-positive gaps limit mechanistic conclusions.',
      'Conditional AR(1) fits are separate from MSE drift training; no joint likelihood-trained drift is claimed.',
      '', 'Evidence: Results/runs/*/manifest.json, history.json, evaluation; Results/learned/pass1.json and pass2.json.',
      'Final-epoch analyses are supplementary and cannot replace the primary selection rule.']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    if include_historical:historical(data)
    freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
    (out/'environment.txt').write_text(freeze)
    print('Final evidence aggregation complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--historical',action='store_true')
    p.add_argument('--source',default='Results/runs_fixed_budget')
    p.add_argument('--baseline-root',default='Results/runs')
    p.add_argument('--skip-joint',action='store_true')
    a=p.parse_args();finalize(a.historical,a.source,a.baseline_root,a.skip_joint)
