"""Frozen UGA EV transfer analysis; every predictor is fitted on AstaZero only.

python -m phantomjam.secondary --prepare
python -m phantomjam.secondary --evaluate
Preparation and evaluation are independent resumable stages; unavailable data or model
artifacts produce explicit blockers. CATS/CARMA frozen counts are reported, not refitted.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from phantomjam.config import repo_root
from phantomjam.assess import fit_simple_baselines, predict_simple_baselines, score_available
from phantomjam.replay import replay_events
from phantomjam.training import load_model
from phantomjam.baseline3_idm import IDM


def read_json(path,default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:return default


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,default=str),encoding='utf-8')


def other_dataset_limits(root):
    """Frozen audit references only; these are not newly executed experiments."""
    records={}
    for name in ('cats_acc','carma1'):
        path=root/f'Results/events_v4/{name}/summary.json'
        frozen=read_json(path,{})
        records[name]={'source':str(path.relative_to(root)),
            'source_kind':'existing frozen audit, not newly downloaded or evaluated',
            'analysed_events':frozen.get('analysed_events'),
            'valid_D_pairs':frozen.get('with_D'),
            'reason':'No usable frozen events' if name=='cats_acc' else 'No held-out test pairs under the frozen time-block split'}
    return records


def uga_counts(events):
    valid=events[events.D.notna()]
    test=valid[valid.split=='test']
    def labels(frame):
        return {'growing':int((frame.label_105==1).sum()),
                'dying':int((frame.label_105==0).sum()),
                'undecided':int(frame.label_105.isna().sum())}
    actual={'events':int(events.event_id.nunique()),'valid_pairs':len(valid),
            'labels':labels(valid),'test_events':int(test.event_id.nunique()),
            'test_pairs':len(test),'test_labels':labels(test)}
    expected={'events':21,'valid_pairs':39,'labels':{'growing':24,'dying':4,'undecided':11},
              'test_events':6,'test_pairs':13,'test_labels':{'growing':6,'dying':1,'undecided':6}}
    if actual!=expected:raise ValueError(f'UGA frozen reconstruction mismatch: actual={actual}; expected={expected}')
    return actual


def prepare(root,out):
    out.mkdir(parents=True,exist_ok=True)
    logs=out/'logs';logs.mkdir(exist_ok=True)
    status={'dataset':'uga_ev','analysis':'secondary only; never pooled with AstaZero',
            'status':'running','steps':[],'other_datasets':other_dataset_limits(root)}
    # Existing frozen summaries are audit records. Preserve their exact bytes even
    # when canonical CLIs regenerate global overview files with fewer local datasets.
    preserved={}
    for relative in ('Results/events_v4/summary.md','Results/events_v4/uga_ev/summary.md',
            'Results/events_v4/uga_ev/summary.json','Results/stats/uga_ev/audit.json',
            'Results/stats/uga_ev/drop_report.json','Results/stats/uga_ev/conversion.json'):
        p=root/relative
        if p.exists():preserved[p]=p.read_bytes()
    commands=[
        ('download','phantomjam.download_external',['--dataset','uga_ev'],600),
        ('convert','phantomjam.load_external',['--dataset','uga_ev'],300),
        ('audit','phantomjam.audit_campaign',['--campaigns','Configs/campaigns_external.toml','--campaign','uga_ev'],300),
        ('pairs','phantomjam.load_campaign',['--campaigns','Configs/campaigns_external.toml','--campaign','uga_ev'],300),
        ('events','phantomjam.events_v4',['--campaign','uga_ev'],300)]
    try:
        for name,module,args,timeout in commands:
            if name=='download':
                raw=root/'Data/raw/uga_ev/rawData'
                # The converter requires these exact public-archive files. An existing
                # authorised local copy avoids a redundant external download.
                required=[raw/'LEADCAR'/f'leadingcar{e}.csv' for e in range(1,13) if e not in (5,7)]
                required += [raw/f'FLWCAR{c}'/f'followingcar_{c}_{e}.csv' for e in range(1,13)
                             if e not in (5,7) for c in (1,2,3) if not(e in (11,12) and c==3)]
                if all(p.exists() and p.stat().st_size>0 for p in required):
                    status['steps'].append({'step':name,'status':'existing local archive reused',
                                            'n_required_raw_files':len(required)})
                    continue
            command=[sys.executable,'-m',module,*args];log=logs/f'{name}.log';tick=time.perf_counter()
            row={'step':name,'command':command,'log':str(log),'status':'running'}
            status['steps'].append(row);save_json(out/'prepare.json',status)
            try:
                with log.open('w',encoding='utf-8') as fh:
                    result=subprocess.run(command,cwd=root,stdout=fh,stderr=subprocess.STDOUT,timeout=timeout)
                row.update(exit_code=result.returncode,seconds=time.perf_counter()-tick)
                if result.returncode:raise RuntimeError(f'{name} exited {result.returncode}; see {log}')
                row['status']='completed'
            except (subprocess.TimeoutExpired,RuntimeError) as exc:
                row['status']='blocked';row['error']=str(exc)
                row['tail']=log.read_text(encoding='utf-8',errors='replace').splitlines()[-12:]
                raise
        path=root/'Data/processed/uga_ev/events_v4.parquet'
        events=pd.read_parquet(path)
        status['counts']=uga_counts(events)
        status['status']='prepared and frozen counts verified'
        status['events_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        pairs_path=root/'Data/processed/uga_ev/pairs.parquet'
        status['pairs_sha256']=hashlib.sha256(pairs_path.read_bytes()).hexdigest()
    except Exception as exc:
        status['status']='blocked';status['blocker']=f'{type(exc).__name__}: {exc}'
        status['next_action']='Provide an authorised copy of the original UGA rawData archive if public Google Drive access fails. Do not substitute data.'
    finally:
        changed=[]
        for path,original in preserved.items():
            if path.exists():
                actual=path.read_bytes()
                target=out/'rebuild'/path.relative_to(root)
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(actual)
                if actual!=original:changed.append(str(path.relative_to(root)))
            path.write_bytes(original)
        status['frozen_summary_files_restored']=len(preserved)
        status['reconstructed_summary_byte_differences']=changed
        save_json(out/'prepare.json',status)
    print(json.dumps(status,indent=2,default=str),flush=True)
    return status


def evaluate(root,out):
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    summary={'dataset':'uga_ev','analysis':'secondary transfer analysis only',
        'fit_dataset':'AstaZero only; no fitting or model selection on UGA',
        'status':'running','predictors':{},'missing':{},'other_datasets':other_dataset_limits(root)}
    prep=read_json(out/'prepare.json',{})
    if prep.get('status')=='blocked':
        summary.update(status='blocked',blocker=prep.get('blocker'))
        save_json(out/'evaluation.json',summary);return summary
    try:
        pairs=pd.read_parquet(root/'Data/processed/uga_ev/pairs.parquet')
        events=pd.read_parquet(root/'Data/processed/uga_ev/events_v4.parquet')
        summary['counts']=uga_counts(events)
        test=events[(events.split=='test') & events.D.notna() & events.scored.astype(bool)].copy()
        if len(test)!=13:raise ValueError(f'Expected all13 UGA test pairs, found {len(test)}')
        test.to_json(out/'frozen_test_targets.json',orient='records',indent=2)
    except Exception as exc:
        summary.update(status='blocked',blocker=f'{type(exc).__name__}: {exc}')
        save_json(out/'evaluation.json',summary);return summary

    def record(name,pred,source,extra=None):
        pred.to_json(out/f'{name}_predictions.json',orient='records',indent=2)
        score,_=score_available(pred,test,n_boot=1000)
        summary['predictors'][name]={'source':source,**score,**(extra or {}),
            'n_predictions':len(pred),
            'n_failed':int(pred.failed.sum()) if 'failed' in pred else int((~np.isfinite(pred.D_hat)).sum()),
            'n_non_positive_gap':int(pred.non_positive_gap.sum()) if 'non_positive_gap' in pred else None}
        save_json(out/'evaluation.json',summary)

    # Every simple baseline parameter is derived from the PRIMARY training events.
    try:
        astazero=pd.read_parquet(root/'Data/processed/astazero/events_v4.parquet')
        fit=fit_simple_baselines(astazero)
        for name,pred in predict_simple_baselines(test,fit).items():
            record(name,pred,'AstaZero v4 train-labelled events only',{'fit':fit})
    except Exception as exc:summary['missing']['simple_baselines']=str(exc)

    for seed in range(5):
        name=f'zero_seed{seed}'
        path=root/f'Results/runs/monotonic_zero_eta0_seed{seed}/best.pt'
        try:
            model,ck=load_model(path,'cpu')
            record(name,replay_events(model,pairs,test),str(path.relative_to(root)),
                   {'selected_epoch':ck.get('epoch'),'seed':seed})
        except Exception as exc:summary['missing'][name]=f'{type(exc).__name__}: {exc}'

    fitted_path=root/'Results/runs/baseline3_idm/fit.json'
    fitted=read_json(fitted_path)
    if fitted is not None:
        try:
            model=IDM(fitted)
            record('baseline3_idm',replay_events(model,pairs,test),str(fitted_path.relative_to(root)))
            residual_path=root/'Results/runs/baseline4_idm_ar1/residuals.json'
            residuals=read_json(residual_path)
            if residuals is None:raise FileNotFoundError(residual_path)
            preds=[]
            for seed in range(20):
                pred=replay_events(model,pairs,test,noise=residuals,seed=seed)
                pred.to_json(out/f'baseline4_seed{seed}_predictions.json',orient='records',indent=2)
                preds.append(pred)
            pred=preds[0].copy();values=np.stack([p.D_hat.to_numpy(float) for p in preds])
            pred['D_hat']=values.mean(0);pred['D_hat_seed_sd']=values.std(0,ddof=1)
            for col in ('failed','non_positive_gap','still_falling'):
                pred[col]=np.stack([p[col].to_numpy(bool) for p in preds]).any(0)
            for col in ('speed_rmse','gap_rmse'):
                pred[col]=np.stack([p[col].to_numpy(float) for p in preds]).mean(0)
            record('baseline4_idm_ar1',pred,str(residual_path.relative_to(root)),{'noise_seeds':list(range(20))})
        except Exception as exc:summary['missing']['baseline4_idm_ar1']=f'{type(exc).__name__}: {exc}'
    else:
        summary['missing']['baseline3_idm']='AstaZero IDM fit.json absent'
        summary['missing']['baseline4_idm_ar1']='Requires the absent AstaZero IDM fit'

    path=root/'Results/runs/baseline5_cf_stability_mlp/best.pt'
    try:
        model,_=load_model(path,'cpu')
        record('baseline5_cf_stability_mlp',replay_events(model,pairs,test),str(path.relative_to(root)))
    except Exception as exc:summary['missing']['baseline5_cf_stability_mlp']=f'{type(exc).__name__}: {exc}'
    zero_rows=[]
    for name,result in summary['predictors'].items():
        if name.startswith('zero_seed'):
            overall=next((s for s in result.get('scores',[]) if s.get('group')=='overall'),{})
            zero_rows.append({'seed':result['seed'],'available':result.get('available',False),**overall})
    summary['zero_seed_scores']=zero_rows
    if zero_rows and all(r['available'] for r in zero_rows):
        summary['zero_seed_mean_spearman']=float(np.mean([r['spearman'] for r in zero_rows]))
        summary['zero_seed_mean_mae']=float(np.mean([r['mae'] for r in zero_rows]))
    summary['status']='completed' if not summary['missing'] else 'partial; missing predictor artifacts explicitly listed'
    summary['interpretation']='Small secondary test (13 pairs,6 events), shifted speed distribution. No AUROC under the frozen small-type rule. Does not decide Pass1/Pass2.'
    save_json(out/'evaluation.json',summary)
    print(json.dumps({'status':summary['status'],'predictors':list(summary['predictors']),
                      'missing':summary['missing'],'counts':summary['counts']},indent=2),flush=True)
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true')
    p.add_argument('--evaluate',action='store_true');p.add_argument('--out-dir')
    a=p.parse_args();root=repo_root();out=Path(a.out_dir) if a.out_dir else root/'Results/secondary/uga_ev'
    if not(a.prepare or a.evaluate):p.error('Select --prepare and/or --evaluate')
    if a.prepare:prepare(root,out)
    if a.evaluate:evaluate(root,out)


if __name__=='__main__':main()
