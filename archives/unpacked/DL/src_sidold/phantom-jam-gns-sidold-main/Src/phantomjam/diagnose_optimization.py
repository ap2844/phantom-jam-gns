"""Read-only optimization diagnostics on fixed training/validation samples.

No test data are accessed and no optimizer updates or experiment-rule changes occur.
Initialization is reconstructed from the recorded seed and constructor configuration;
selected/final stages are read from best.pt/last.pt. All diagnostics remain exploratory.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from phantomjam.config import repo_root
from phantomjam.learn_data import load_learning_data,TYPES
from phantomjam.models import MonotonicDrift,CFMLP,corrupt_inputs,random_walk_noise,derivatives
from phantomjam.training import load_model


def read_json(path,default=None):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:return default


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,default=str,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def distribution(values):
    """Population variance and fixed quantiles; finite-value count is always explicit."""
    a=np.asarray(values,dtype=float).ravel();finite=a[np.isfinite(a)]
    result={'n':len(a),'n_finite':len(finite)}
    if not len(finite):return result
    q=np.quantile(finite,[0,.01,.05,.5,.95,.99,1.])
    result.update(mean=float(finite.mean()),variance=float(finite.var(ddof=0)),
        std=float(finite.std(ddof=0)),minimum=float(q[0]),p01=float(q[1]),p05=float(q[2]),
        median=float(q[3]),p95=float(q[4]),p99=float(q[5]),maximum=float(q[6]))
    return result


def activation_summary(preactivation):
    z=np.asarray(preactivation,dtype=float);a=np.tanh(z)
    return {'preactivation':distribution(z),'activation':distribution(a),
        'fraction_abs_activation_gt_0_95':float(np.mean(abs(a)>.95)),
        'fraction_abs_activation_gt_0_99':float(np.mean(abs(a)>.99)),
        'mean_tanh_derivative':float(np.mean(1-a*a))}


def state_sha256(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def recreate_initial_model(checkpoint):
    """Match training's seeded CPU constructor before .to(device), preserving caller RNG.

    load_learning_data/statistic reductions perform no Torch RNG draws. In training,
    torch.manual_seed(seed) therefore directly precedes the first random model weights.
    No historical initialization checkpoint exists, so that historical identity is a
    source/config reconstruction, not an independent observed-initial-state comparison.
    """
    manifest=checkpoint['manifest'];seed=int(manifest['seed'])
    cls=CFMLP if checkpoint.get('architecture')=='cf_mlp' else MonotonicDrift
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model=cls(checkpoint['mean'],checkpoint['scale'],hidden=checkpoint.get('hidden',64))
    return model.cpu().eval()


def sampled_split(data,name,n,seed):
    """Fixed sample indices determined without reading any test array."""
    d=data[name];rng=np.random.default_rng(seed)
    ix=np.sort(rng.choice(len(d['x']),size=min(n,len(d['x'])),replace=False))
    return {'x':torch.as_tensor(d['x'][ix],dtype=torch.float32),
            'y':torch.as_tensor(d['y'][ix],dtype=torch.float32),
            'c':torch.as_tensor(d['c'][ix],dtype=torch.long),
            'indices':ix,'n_population':len(d['x'])}


def activation_metrics(model,x,c):
    if not isinstance(model,MonotonicDrift):
        return {'available':False,'reason':'Instrumentation defined for monotonic drift only'}
    layers=[]
    with torch.no_grad():
        z=(x-model.mean)/model.scale*model.sign
        for i,layer in enumerate(model.layers[:-1]):
            pre=layer(z,c);z=torch.tanh(pre)
            layers.append({'layer':i+1,**activation_summary(pre.numpy())})
    return {'available':True,'layers':layers}


def gradient_summary(loss,parameters):
    gradients=torch.autograd.grad(loss,parameters,allow_unused=True)
    vectors=[g.detach().reshape(-1) for g in gradients if g is not None]
    flat=torch.cat(vectors) if vectors else torch.zeros(1)
    return {'l2_norm':float(flat.double().square().sum().sqrt()),
            'max_abs':float(flat.abs().max()),'n_parameters_with_gradient':int(flat.numel()),
            'finite':bool(torch.isfinite(flat).all())},flat


def group_metrics(model,x,y,c,delta,alpha):
    xn,yn=corrupt_inputs(x,y,delta,alpha)
    parameters=tuple(p for p in model.parameters() if p.requires_grad)
    pred=model(x,c);predn=model(xn,c)
    loss=(pred-y).square().mean();lossn=(predn-yn).square().mean()
    grad,g=gradient_summary(loss,parameters);gradn,gn=gradient_summary(lossn,parameters)
    denominator=float(g.double().norm()*gn.double().norm())
    cosine=float(torch.dot(g.double(),gn.double())/denominator) if denominator>0 else None
    d=derivatives(model,x,c).detach().numpy()
    output={'n_samples':len(x),'clean_mse':float(loss.detach()),
        'intervened_target_mse':float(lossn.detach()),
        'observed_acceleration':distribution(y.numpy()),
        'intervened_acceleration_target':distribution(yn.numpy()),
        'prediction_clean_inputs':distribution(pred.detach().numpy()),
        'prediction_corrupted_inputs':distribution(predn.detach().numpy()),
        'clean_loss_gradient':grad,'intervened_loss_gradient':gradn,
        'gradient_cosine_clean_vs_intervened':cosine,
        'activations_clean':activation_metrics(model,x,c),
        'activations_corrupted':activation_metrics(model,xn,c),
        'physical_derivatives_clean_inputs':{
            key:{'units':unit,**distribution(d[:,j])}
            for j,key,unit in [(0,'fs','1/s^2'),(1,'fdv','1/s'),(2,'fv','1/s')]}}
    return output


def stage_metrics(model,samples,manifest):
    seed=int(manifest['seed']);eta=float(manifest['eta_mps'])
    alpha=float(manifest['alpha']);results={}
    for offset,(name,sample) in enumerate(samples.items()):
        x,y,c=sample['x'],sample['y'],sample['c']
        # CPU draws match across modes and stages for the same seed/split. They do
        # not claim to reproduce the distinct CUDA generator's historical draws.
        rng=torch.Generator(device='cpu').manual_seed(seed+2000+offset*100_000)
        delta=random_walk_noise(len(x),eta,'cpu',rng)
        result={'all':group_metrics(model,x,y,c,delta,alpha)}
        for ci,typ in enumerate(TYPES):
            mask=c==ci
            if mask.any():result[typ]=group_metrics(model,x[mask],y[mask],c[mask],delta[mask],alpha)
            else:result[typ]={'n_samples':0,'status':'controller absent from fixed sample'}
        results[name]=result
    return results


def clean_history(history):
    # Whole saved histories are scalar metrics, not reconstructed activation traces.
    keys=('epoch','train_mse','clean_train_mse_sample','val_mse','gradient_norm','seconds')
    return [{k:row[k] for k in keys if k in row} for row in history]


def diagnose_run(path,samples,out):
    manifest=read_json(path/'manifest.json',{})
    result={'run':path.name,'manifest':manifest,'analysis':'exploratory optimization diagnostic',
            'test_used':False,'stages':{},'missing':{},
            'history':clean_history(read_json(path/'history.json',[])),
            'limitations':['No epoch-by-epoch saved activation or derivative history exists.',
                'Initialization is a deterministic code/config reconstruction, not an archived initial-state observation.',
                'CPU diagnostic random walks are matched across arms; historical CUDA draws are not replayed.',
                'Metrics characterize optimization and fit; they do not by themselves prove physical damping.']}
    if not manifest:return {'run':path.name,'status':'missing manifest'}
    ck=None
    for label,name in [('selected','best.pt'),('final','last.pt')]:
        checkpoint_path=path/name
        if not checkpoint_path.exists():
            result['missing'][label]=f'{name} unavailable';continue
        model,current=load_model(checkpoint_path,'cpu');ck=current if ck is None else ck
        result['stages'][label]={'checkpoint':name,'epoch_zero_based':current.get('epoch'),
            'state_sha256':state_sha256(model),
            'metrics':stage_metrics(model,samples,manifest)}
    if ck is not None:
        initial=recreate_initial_model(ck)
        result['stages']['initial']={'state_sha256':state_sha256(initial),
            'reconstruction':'training CPU constructor immediately after torch.manual_seed(recorded_seed)',
            'metrics':stage_metrics(initial,samples,manifest)}
        result['normalisation_matches_checkpoint']=True
    result['status']='complete for saved initial/selected/final stages' if not result['missing'] else 'partial; missing checkpoints listed'
    write_json(out/f'{path.name}.json',result)
    return result


def summarise_run(result):
    row={'run':result['run'],'mode':result['manifest'].get('mode'),
         'eta_percent':result['manifest'].get('eta_percent'),'seed':result['manifest'].get('seed'),
         'epochs_executed':len(result.get('history',[]))}
    for stage,s in result.get('stages',{}).items():
        val=s['metrics']['val']['all'];train=s['metrics']['train']['all']
        row[stage]={'epoch_zero_based':s.get('epoch_zero_based'),
            'train_clean_mse':train['clean_mse'],'val_clean_mse':val['clean_mse'],
            'train_intervened_mse':train['intervened_target_mse'],
            'val_intervened_mse':val['intervened_target_mse'],
            'train_prediction_variance':train['prediction_clean_inputs'].get('variance'),
            'train_observed_variance':train['observed_acceleration'].get('variance'),
            'train_intervened_target_variance':train['intervened_acceleration_target'].get('variance'),
            'train_gradient_clean_l2':train['clean_loss_gradient']['l2_norm'],
            'train_gradient_intervened_l2':train['intervened_loss_gradient']['l2_norm'],
            'train_gradient_cosine':train['gradient_cosine_clean_vs_intervened'],
            'saturation_gt099_clean_by_layer':[layer['fraction_abs_activation_gt_0_99'] for layer in train['activations_clean'].get('layers',[])],
            'mean_physical_derivatives':{key:stats.get('mean') for key,stats in train['physical_derivatives_clean_inputs'].items()}}
    return row


def run(runs_root=None,out_dir=None,train_samples=4096,val_samples=8192,modes=None,max_runs=None):
    root=repo_root();runs_root=Path(runs_root) if runs_root else root/'Results/runs'
    out=Path(out_dir) if out_dir else root/'Results/diagnostics/optimization';out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    # Loading validates split construction; no test array is read by sampling or metrics.
    data=load_learning_data()
    samples={'train':sampled_split(data,'train',train_samples,20261127),
             'val':sampled_split(data,'val',val_samples,20261128)}
    sample_record={name:{'n_sample':len(s['indices']),'n_population':s['n_population'],
        'row_indices':s['indices'].tolist(),'sha256':hashlib.sha256(s['indices'].tobytes()).hexdigest(),
        'counts_by_controller':{typ:int((s['c']==ci).sum()) for ci,typ in enumerate(TYPES)}} for name,s in samples.items()}
    write_json(out/'samples.json',sample_record)
    paths=[]
    for path in sorted(runs_root.glob('monotonic_*/manifest.json')):
        manifest=read_json(path,{})
        if modes and manifest.get('mode') not in modes:continue
        paths.append(path.parent)
    if max_runs is not None:paths=paths[:max_runs]
    rows=[];failures=[];tick=time.perf_counter()
    for path in paths:
        try:
            result=diagnose_run(path,samples,out)
            row=summarise_run(result);rows.append(row)
            print(json.dumps({'run':path.name,'selected_epoch':row.get('selected',{}).get('epoch_zero_based'),
                              'final_epoch':row.get('final',{}).get('epoch_zero_based'),'status':result['status']}),flush=True)
        except Exception as exc:
            failure={'run':path.name,'error':f'{type(exc).__name__}: {exc}'}
            failures.append(failure);write_json(out/f'{path.name}_failure.json',failure)
        write_json(out/'summary.json',{'analysis':'exploratory; train/val only','runs':rows,'failures':failures,
                    'n_runs_diagnosed':len(rows),'n_runs_requested':len(paths),'test_used':False,
                    'seconds':time.perf_counter()-tick})
    summary={'analysis':'exploratory; train/val only','runs':rows,'failures':failures,
        'n_runs_diagnosed':len(rows),'n_runs_requested':len(paths),'test_used':False,
        'seconds':time.perf_counter()-tick,'missing_epochwise_activation_history':True}
    write_json(out/'summary.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-root');p.add_argument('--out-dir');p.add_argument('--train-samples',type=int,default=4096)
    p.add_argument('--val-samples',type=int,default=8192);p.add_argument('--modes')
    p.add_argument('--max-runs',type=int)
    a=p.parse_args()
    result=run(a.runs_root,a.out_dir,a.train_samples,a.val_samples,
               a.modes.split(',') if a.modes else None,a.max_runs)
    print(json.dumps({k:v for k,v in result.items() if k not in ('runs','failures')},indent=2))


if __name__=='__main__':main()
