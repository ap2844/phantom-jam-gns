"""Supplementary matched-fit, collision, health and common-support diagnostics."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from phantomjam.config import repo_root
from phantomjam.learn_data import load_learning_data,TYPES
from phantomjam.training import load_model
from phantomjam.experiment import stability_curves,rollout_health

COLORS={'zero':'#394a5c','plain':'#21868a','corrected':'#c34d45','partial':'#8970ae'}


def symmetric_ratio(a,b):
    if not np.isfinite(a) or not np.isfinite(b) or min(a,b)<=0:return float('inf')
    return max(a,b)/min(a,b)


def matched_comparisons(frame,caliper=1.25):
    rows=[]
    for (checkpoint,seed,eta),f in frame.groupby(['checkpoint','seed','eta_percent']):
        if not {'plain','corrected'}.issubset(set(f['mode'])):continue
        p=f[f['mode']=='plain'].iloc[0];c=f[f['mode']=='corrected'].iloc[0]
        vr=symmetric_ratio(p.acc_min_val_mse,c.acc_min_val_mse)
        rr=symmetric_ratio(p.speed_rmse,c.speed_rmse)
        rows.append({'checkpoint':checkpoint,'seed':int(seed),'eta_percent':float(eta),
          'validation_mse_ratio':vr,'trajectory_rmse_ratio':rr,'validation_match':vr<=caliper,
          'validation_and_trajectory_match':vr<=caliper and rr<=caliper,
          'plain_fsr':p.false_stability_rate,'corrected_fsr':c.false_stability_rate,
          'fsr_difference':c.false_stability_rate-p.false_stability_rate,
          'plain_collision_rate':p.collision_rate,'corrected_collision_rate':c.collision_rate})
    return pd.DataFrame(rows)


def support_comparisons(curves,runs):
    supported=curves[curves.supported.astype(bool)].copy()
    rows=[];global_rows=[]
    for (checkpoint,controller),f in curves.groupby(['checkpoint','controller']):
        names=runs[runs.checkpoint==checkpoint].run.unique()
        sets=[set(supported[(supported.checkpoint==checkpoint)&(supported.controller==controller)&(supported.run==name)].speed) for name in names]
        common=set.intersection(*sets) if sets else set()
        global_rows.append({'checkpoint':checkpoint,'controller':controller,'n_models':len(names),
                            'common_speeds':sorted(common),'n_common_bins':len(common)})
    for (checkpoint,seed,eta),group in runs[runs['mode']!='zero'].groupby(['checkpoint','seed','eta_percent']):
        controls=runs[(runs.checkpoint==checkpoint)&(runs.seed==seed)&(runs['mode']=='zero')]
        group=pd.concat([group,controls]).drop_duplicates('run')
        for controller in TYPES:
            fs=supported[(supported.checkpoint==checkpoint)&(supported.controller==controller)]
            sets=[set(fs[fs.run==name].speed) for name in group.run]
            common=set.intersection(*sets) if sets else set()
            for _,run in group.iterrows():
                own=fs[fs.run==run.run];matched=own[own.speed.isin(common)]
                row={'checkpoint':checkpoint,'seed':int(seed),'eta_percent':float(eta),
                     'mode':run['mode'],'run':run.run,'controller':controller,
                     'n_models_in_comparison':len(group),'n_own_bins':len(own),
                     'n_common_bins':len(common),'common_speeds':sorted(common)}
                for metric in ('fs','fdv','fv','margin','gap'):
                    row['own_mean_'+metric]=float(own[metric].mean()) if len(own) else None
                    row['common_mean_'+metric]=float(matched[metric].mean()) if len(matched) else None
                rows.append(row)
    return pd.DataFrame(rows),global_rows


def validation_metrics(model,data):
    x,y,c=(data['val'][k] for k in ('x','y','c'))
    sums=np.zeros(3);counts=np.zeros(3,dtype=int)
    with torch.no_grad():
        for start in range(0,len(x),8192):
            xx=torch.tensor(x[start:start+8192]);cc=torch.tensor(c[start:start+8192])
            err=(model(xx,cc)-torch.tensor(y[start:start+8192])).square().numpy()
            for i in range(3):
                m=c[start:start+8192]==i;sums[i]+=err[m].sum();counts[i]+=m.sum()
    return {name:float(sums[i]/counts[i]) for i,name in enumerate(TYPES)}


def plots(runs,matched,support,out):
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    for checkpoint,f in runs.groupby('checkpoint'):
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for mode,g in f.groupby('mode'):
            for ax,metric,label in zip(axes,['acc_min_val_mse','speed_rmse'],['Clean ACC-min validation acceleration MSE','Closed-loop test speed RMSE (m/s)']):
                ax.scatter(g[metric],g.false_stability_rate,label=mode,color=COLORS[mode],alpha=.65,s=25)
                ax.set(xlabel=label,ylabel='False-stability rate (54 growing ACC-min pairs)')
        axes[0].set_xscale('log');axes[0].legend();fig.tight_layout()
        fig.savefig(out/f'fit_vs_false_stability_{checkpoint}.png',dpi=180);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(12,3.5))
        for mode,g in f.groupby('mode'):
            for ax,key,label in zip(axes,['numeric_completion_rate','collision_free_completion_rate','health_speed_rmse'],['60s finite completion rate','60s collision-free completion rate','60s speed RMSE (m/s)']):
                means=g.groupby('eta_percent')[key].mean()
                ax.plot(means.index,means.values,'o-',color=COLORS[mode],label=mode,ms=3)
                ax.set(xlabel='Noise (% frozen speed SD)',ylabel=label)
        axes[0].legend();fig.tight_layout();fig.savefig(out/f'health_60s_{checkpoint}.png',dpi=180);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(12,3.5))
        s=support[(support.checkpoint==checkpoint)&(support.controller=='ACC-min')]
        for mode,g in s.groupby('mode'):
            for ax,key,label in zip(axes,['fs','fv','fdv'],['f_s (1/s²)','f_v (1/s)','f_dv (1/s)']):
                for scope,style in [('own','--'),('common','-')]:
                    vals=g.groupby('eta_percent')['%s_mean_%s'%(scope,key)].mean()
                    ax.plot(vals.index,vals.values,style,color=COLORS[mode],label=mode+' '+scope)
                ax.set(xlabel='Noise (%)',ylabel=label)
        axes[0].legend(fontsize=6,ncol=2);fig.tight_layout();fig.savefig(out/f'derivatives_common_vs_own_{checkpoint}.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,4))
        for mode,g in s.groupby('mode'):
            for scope,style in [('own','--'),('common','-')]:
                v=g.groupby('eta_percent')[scope+'_mean_margin'].mean()
                ax.plot(v.index,v.values,style,color=COLORS[mode],label=mode+' '+scope)
        ax.axhline(0,color='gray',lw=.7);ax.legend(fontsize=7,ncol=2)
        ax.set(xlabel='Noise (%)',ylabel='Equilibrium margin (1/s²)',title='Dashed: own support; solid: common-speed intersection')
        fig.tight_layout();fig.savefig(out/f'margin_common_vs_own_{checkpoint}.png',dpi=180);plt.close(fig)


def run(runs_root=None,out_dir=None,final_checkpoints=True,require_fixed=False):
    torch.set_num_threads(1)
    root=repo_root();runs_root=Path(runs_root or root/'Results/runs')
    out=Path(out_dir or root/'Results/diagnostics/dynamics');out.mkdir(parents=True,exist_ok=True)
    data=load_learning_data();test=data['events'].query("split == 'test'")
    rows=[];pairs=[];curve_rows=[]
    for manifest in sorted(runs_root.glob('monotonic_*/manifest.json')):
        m=json.loads(manifest.read_text());path=manifest.parent
        if m.get('status')!='completed':continue
        if require_fixed and not(m.get('fixed_budget') and m.get('epochs_completed')==100):continue
        if not(path/'evaluation/predictions.json').exists():continue
        checkpoints=['selected']+(['final'] if final_checkpoints else [])
        for checkpoint in checkpoints:
            dest=out/path.name/checkpoint;dest.mkdir(parents=True,exist_ok=True)
            model,ck=load_model(path/('best.pt' if checkpoint=='selected' else 'last.pt'))
            pred_file=path/('evaluation/predictions.json' if checkpoint=='selected' else 'final_epoch/evaluation/predictions.json')
            if pred_file.exists():pred=pd.read_json(pred_file)
            else:
                from phantomjam.replay import replay_events
                pred=replay_events(model,data['pairs'],test)
            joined=test.merge(pred,on=['event_id','pair_id'],how='left',validate='one_to_one')
            assert len(joined)==84
            val=validation_metrics(model,data)
            health_file=dest/'health.json'
            if health_file.exists():health=json.loads(health_file.read_text())
            else:
                health=rollout_health(model,data);health_file.write_text(json.dumps(health,indent=2))
            curves=stability_curves(model,data)
            for curve in curves:curve_rows.append({'run':path.name,'checkpoint':checkpoint,**curve})
            growing=joined[(joined.controller_type=='ACC-min')&(joined.label_105==1)]
            failures=int(joined.failed.fillna(True).sum());collisions=int(joined.non_positive_gap.fillna(False).sum())
            h_n=health.get('n_windows',0);h_fail=health.get('n_failed',0);h_col=health.get('n_non_positive_gap',0)
            row={'run':path.name,'checkpoint':checkpoint,'mode':m['mode'],'eta_percent':m['eta_percent'],
                 'seed':m['seed'],'fixed_budget':m.get('fixed_budget',False),'epochs_completed':m.get('epochs_completed'),
                 'selected_epoch':int(ck['epoch']),'n_pairs':84,'n_failed':failures,'failure_rate':failures/84,
                 'n_collision_pairs':collisions,'collision_rate':collisions/84,
                 'n_events':21,'n_collision_events':int(joined[joined.non_positive_gap.fillna(False)].event_id.nunique()),
                 'acc_min_val_mse':val['ACC-min'],'val_mse':float(sum(val[t]*(data['val']['c']==i).sum() for i,t in enumerate(TYPES))/len(data['val']['c'])),
                 'false_stability_rate':float((growing.D_hat<1).mean()) if not growing.failed.fillna(True).any() else None,
                 'speed_rmse':float(joined.speed_rmse.mean()),'gap_rmse':float(joined.gap_rmse.mean()),
                 'amplification_mae':float((joined.D_hat-joined.D).abs().mean()),
                 'health_n_windows':h_n,'numeric_completion_rate':health.get('completion_rate'),
                 'collision_free_completion_rate':health.get('collision_free_completion_rate',
                      (h_n-h_fail-h_col+health.get('n_failure_and_collision',0))/h_n if h_n else None),
                 'health_n_failed':h_fail,'health_n_collision_windows':h_col,
                 'health_speed_rmse':health.get('speed_rmse'),'health_gap_rmse':health.get('gap_rmse')}
            rows.append(row)
            for _,q in joined.iterrows():
                pairs.append({k:row[k] for k in ('run','checkpoint','mode','eta_percent','seed')}|{
                    'event_id':q.event_id,'pair_id':q.pair_id,'controller':q.controller_type,
                    'non_positive_gap':bool(q.non_positive_gap),'failed':bool(q.failed),
                    'D':q.D,'D_hat':q.D_hat,'speed_rmse':q.speed_rmse,'gap_rmse':q.gap_rmse})
            (dest/'metrics.json').write_text(json.dumps(row,indent=2))
            print(json.dumps({k:row[k] for k in ('run','checkpoint','false_stability_rate','collision_rate','numeric_completion_rate')}),flush=True)
    f=pd.DataFrame(rows);p=pd.DataFrame(pairs);curves=pd.DataFrame(curve_rows)
    f.to_json(out/'runs.json',orient='records',indent=2);p.to_json(out/'pair_predictions.json',orient='records',indent=2)
    curves.to_json(out/'equilibria.json',orient='records',indent=2)
    matched=matched_comparisons(f);matched.to_json(out/'matched_fit.json',orient='records',indent=2)
    supports,global_support=support_comparisons(curves,f)
    supports.to_json(out/'common_vs_own_support.json',orient='records',indent=2)
    summary={'role':'supplementary; no frozen analyses replaced','n_runs':len(f),'fit_caliper':1.25,
             'global_common_support':global_support,'matched_fit':{},'c2':'pending explicit approval'}
    for checkpoint,g in matched.groupby('checkpoint'):
        summary['matched_fit'][checkpoint]={'n_comparisons':len(g),'n_validation_matched':int(g.validation_match.sum()),
            'n_validation_and_trajectory_matched':int(g.validation_and_trajectory_match.sum()),
            'validation_matched_mean_fsr_difference':float(g[g.validation_match].fsr_difference.mean()) if g.validation_match.any() else None,
            'joint_matched_mean_fsr_difference':float(g[g.validation_and_trajectory_match].fsr_difference.mean()) if g.validation_and_trajectory_match.any() else None}
    groups=p.groupby(['checkpoint','mode','eta_percent','seed','event_id'],dropna=False)
    counts=groups.agg(n_pairs=('pair_id','size'),n_collisions=('non_positive_gap','sum'),n_failed=('failed','sum')).reset_index()
    counts['collision_rate']=counts.n_collisions/counts.n_pairs
    counts.to_json(out/'collisions_by_event.json',orient='records',indent=2)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));plots(f,matched,supports,out/'figures')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--runs-root');parser.add_argument('--out-dir')
    parser.add_argument('--selected-only',action='store_true');parser.add_argument('--require-fixed',action='store_true')
    a=parser.parse_args();run(a.runs_root,a.out_dir,not a.selected_only,a.require_fixed)
