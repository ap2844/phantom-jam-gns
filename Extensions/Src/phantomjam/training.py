"""Reproducible MSE audit; resumable full optimizer and RNG checkpoints."""
import argparse
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
import numpy as np
import torch
from phantomjam.config import load_config, repo_root
from phantomjam.learn_data import load_learning_data, validate_frozen_counts
from phantomjam.models import MonotonicDrift, CFMLP, corrupt_inputs, random_walk_noise


def load_model(path,device='cpu'):
    ck=torch.load(path,map_location=device,weights_only=False)
    cls=CFMLP if ck.get('architecture')=='cf_mlp' else MonotonicDrift
    m=cls(ck['mean'],ck['scale'],hidden=ck.get('hidden',64)).to(device)
    m.load_state_dict(ck['model']);m.eval()
    return m,ck


def train(noise_mode='zero',eta=0.,seed=0,*,data=None,epochs=None,steps_cap=None,
          out_root=None,device=None,resume=True,architecture='monotonic',batch_size=None,fixed_budget=False):
    cfg=load_config('Configs/training.toml')
    epochs=epochs or cfg['epochs'];steps_cap=steps_cap or cfg['steps_cap']
    batch_size=batch_size or cfg['batch_size']
    if noise_mode not in ('zero','plain','corrected','partial'):
        raise ValueError(noise_mode)
    alpha={'zero':0.,'plain':0.,'corrected':1.,'partial':cfg['partial_alpha']}[noise_mode]
    if noise_mode=='zero' and eta != 0: raise ValueError('zero mode requires eta=0')
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(min(8,int(os.getenv('SLURM_CPUS_PER_TASK','4'))))
    torch.manual_seed(seed);np.random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    data=data or load_learning_data()
    counts=validate_frozen_counts(data['events'])
    tr,va=data['train'],data['val']
    mean=tr['x'].mean(0);scale=np.maximum(tr['x'].std(0),1e-5)
    cls=CFMLP if architecture=='cf_mlp' else MonotonicDrift
    model=cls(mean,scale,hidden=cfg['hidden']).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    tensors={}
    for name,d in [('train',tr),('val',va)]:
        tensors[name]=tuple(torch.as_tensor(d[k],device=device) for k in ('x','y','c'))
    x,y,c=tensors['train'];vx,vy,vc=tensors['val']
    # Separate generators ensure paired arms share sampled rows and random walks.
    index_rng=torch.Generator(device=device).manual_seed(seed+1000)
    noise_rng=torch.Generator(device=device).manual_seed(seed+2000)
    path=Path(out_root or repo_root()/'Results/runs')/f'{architecture}_{noise_mode}_eta{eta:g}_seed{seed}'
    path.mkdir(parents=True,exist_ok=True)
    history=[];best=float('inf');bad=0;start_epoch=0
    last=path/'last.pt'
    if resume and last.exists():
        ck=torch.load(last,map_location=device,weights_only=False)
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        history=ck['history'];best=ck['best'];bad=ck['bad'];start_epoch=ck['epoch']+1
        index_rng.set_state(ck['index_rng'].cpu());noise_rng.set_state(ck['noise_rng'].cpu())
    manifest={'mode':noise_mode,'eta_percent':eta,'eta_mps':eta/100*cfg['speed_sd_mps'],
       'alpha':alpha,'seed':seed,'architecture':architecture,'config':cfg,'epochs_requested':epochs,
       'steps_cap':steps_cap,'batch_size':batch_size,'counts':counts,'device':str(device),
       'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
       'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,
       'train_rows':len(x),'validation_rows':len(vx),'objective':'acceleration MSE',
       'status':'running','test_used_for_selection':False,'fixed_budget':fixed_budget,
       'steps_per_epoch':min(math.ceil(len(x)/batch_size),steps_cap)}
    manifest['source_sha256']={str(p.relative_to(repo_root())):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__),Path(__file__).with_name('models.py'),Path(__file__).with_name('learn_data.py'),repo_root()/'Configs/training.toml']}
    manifest['data_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (repo_root()/'Data/processed/astazero').glob('*.parquet') if p.name in ('pairs.parquet','events_v4.parquet')}
    (path/'manifest.json').write_text(json.dumps(manifest,indent=2,default=str))
    steps=min(math.ceil(len(x)/batch_size),steps_cap)
    begin=time.perf_counter()
    for epoch in range(start_epoch,epochs):
        tick=time.perf_counter();model.train();loss_sum=0.
        for step in range(steps):
            idx=torch.randint(len(x),(min(batch_size,len(x)),),device=device,generator=index_rng)
            xx,yy=x[idx],y[idx]
            # Generate noise even for zero to keep RNG behavior identical across arms.
            delta=random_walk_noise(len(idx),manifest['eta_mps'],device,noise_rng)
            xx,yy=corrupt_inputs(xx,yy,delta,alpha)
            pred=model(xx,c[idx]);loss=(pred-yy).square().mean()
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
            opt.step();loss_sum+=float(loss.detach())
        model.eval()
        with torch.no_grad():
            val=float((model(vx,vc)-vy).square().mean())
            clean=float((model(x[:min(len(x),16384)],c[:min(len(x),16384)])-y[:min(len(x),16384)]).square().mean())
        row={'epoch':epoch,'train_mse':loss_sum/steps,'clean_train_mse_sample':clean,
             'val_mse':val,'seconds':time.perf_counter()-tick,'gradient_norm':float(norm)}
        history.append(row)
        improved=val<best-1e-8
        if improved:best=val;bad=0
        else:bad+=1
        ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'mean':mean,'scale':scale,
            'hidden':cfg['hidden'],'architecture':architecture,'epoch':epoch,'history':history,
            'best':best,'bad':bad,'index_rng':index_rng.get_state(),'noise_rng':noise_rng.get_state(),
            'manifest':manifest}
        torch.save(ck,last)
        if improved:torch.save(ck,path/'best.pt')
        (path/'history.json').write_text(json.dumps(history,indent=2))
        print(json.dumps(row),flush=True)
        if not fixed_budget and bad>=cfg['patience']:break
    manifest.update(status='completed',epochs_completed=len(history),best_val_mse=best,
        runtime_seconds=sum(h['seconds'] for h in history),resume_session_runtime_seconds=time.perf_counter()-begin,
        peak_gpu_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0)
    (path/'manifest.json').write_text(json.dumps(manifest,indent=2,default=str))
    model,_=load_model(path/'best.pt',device)
    return model,path


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',default='zero');p.add_argument('--eta',type=float,default=0)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--epochs',type=int);p.add_argument('--steps-cap',type=int)
    p.add_argument('--out-root');p.add_argument('--device');p.add_argument('--architecture',default='monotonic')
    a=p.parse_args();train(a.mode,a.eta,a.seed,epochs=a.epochs,steps_cap=a.steps_cap,out_root=a.out_root,
                         device=a.device,architecture=a.architecture)


if __name__=='__main__': main()
