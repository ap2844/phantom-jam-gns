"""Independent cf-stability-style MLPs, acceleration + five-second trajectory training."""
import argparse
import json
import math
import os
import platform
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from phantomjam.config import load_config, repo_root
from phantomjam.learn_data import load_learning_data, TYPES
from phantomjam.models import CFMLP
from phantomjam.replay import replay_events
from phantomjam.assess import score_available


def segment_bank(frame, horizon=50, warmup=30):
    """Return CPU chunk arrays; sampling never crosses a chunk/split boundary."""
    chunks = []
    for _, g in frame.groupby('chunk_id', observed=True):
        g = g.sort_values('t')
        if len(g) < horizon+warmup+1:
            continue
        if not np.allclose(np.diff(g.t), .1, atol=1e-5):
            raise ValueError('Noncontiguous rollout chunk')
        chunks.append(g[['v_lead','x_lead','v','gap']].to_numpy(np.float32))
    if not chunks:
        raise ValueError('No complete rollout segment within this controller/split')
    return chunks


def sample_segments(bank, count, rng, device, horizon=50):
    """Uniform recorded window ends (memoryless window=1), with upstream tail masking."""
    ends = np.cumsum([len(b) for b in bank])
    choices = rng.integers(int(ends[-1]), size=count)
    chunks = np.searchsorted(ends, choices, side='right')
    starts = choices-np.r_[0,ends[:-1]][chunks]
    segments, masks = [], []
    for j,start in zip(chunks,starts):
        b = bank[j]
        indices = int(start)+np.arange(horizon+1)
        masks.append(indices < len(b))
        segments.append(b[np.minimum(indices,len(b)-1)])
    return (torch.as_tensor(np.stack(segments),device=device),
            torch.as_tensor(np.stack(masks),device=device))


def predict(net, x, mean, scale):
    z = (x-mean)/scale
    return net(torch.stack((z[:,0], z[:,2], -z[:,1]), dim=1)).squeeze(-1)


def rollout_losses(net, seg, mean, scale):
    """50 future-state errors: normalized gap MSE + normalized speed MSE."""
    seg, mask = seg
    v = seg[:,0,2]
    pos = seg[:,0,1]-seg[:,0,3]
    gap_error, speed_error = [], []
    for k in range(seg.shape[1]-1):
        x = torch.stack((seg[:,k,1]-pos, seg[:,k,0]-v, v), dim=1)
        a = predict(net, x, mean, scale)
        v = torch.clamp_min(v+.1*a, 0)
        pos = pos+.1*v
        gap_error.append(seg[:,k+1,1]-pos-seg[:,k+1,3])
        speed_error.append(v-seg[:,k+1,2])
    ge, ve = torch.stack(gap_error), torch.stack(speed_error)
    valid = mask[:,1:].T
    n = valid.sum().clamp_min(1)
    gap_mse = torch.where(valid,ge.square(),0).sum()/n
    speed_mse = torch.where(valid,ve.square(),0).sum()/n
    normalized = gap_mse/scale[0].square()+speed_mse/scale[2].square()
    return normalized, gap_mse.sqrt(), speed_mse.sqrt()


def full_validation(net, bank, mean, scale, device, warmup=30):
    """Release selection metric: mean per-chunk spacing RMSE, complete closed-loop remainder."""
    lengths = np.array([len(b)-warmup+1 for b in bank])
    segments = np.zeros((len(bank), int(lengths.max()), 4), np.float32)
    for j,b in enumerate(bank):
        segments[j,:lengths[j]] = b[warmup-1:]
        segments[j,lengths[j]:] = b[-1]
    seg = torch.as_tensor(segments,device=device)
    lens = torch.as_tensor(lengths,device=device)
    v = seg[:,0,2]
    pos = seg[:,0,1]-seg[:,0,3]
    gap_sse, speed_sse = torch.zeros_like(v), torch.zeros_like(v)
    for k in range(seg.shape[1]-1):
        a = predict(net,torch.stack((seg[:,k,1]-pos,seg[:,k,0]-v,v),dim=1),mean,scale)
        v = torch.clamp_min(v+.1*a,0)
        pos = pos+.1*v
        active = k+1 < lens
        gap_sse += torch.where(active,(seg[:,k+1,1]-pos-seg[:,k+1,3]).square(),0)
        speed_sse += torch.where(active,(v-seg[:,k+1,2]).square(),0)
    return (gap_sse/(lens-1)).sqrt().mean(), (speed_sse/(lens-1)).sqrt().mean()


def train_baseline5(data=None, out_dir=None, device=None, epochs=None, steps_cap=None):
    data = data or load_learning_data()
    cfg = load_config('Configs/baselines.toml')['baseline5_cf_stability_mlp']['train']
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(min(8, int(os.getenv('SLURM_CPUS_PER_TASK','4'))))
    torch.manual_seed(cfg['seed'])
    torch.use_deterministic_algorithms(True)
    out = Path(out_dir or repo_root()/'Results/runs/baseline5_cf_stability_mlp')
    out.mkdir(parents=True, exist_ok=True)
    epochs = epochs or cfg['max_epochs']
    steps_cap = steps_cap or cfg['steps_per_epoch']
    model = CFMLP(np.zeros(3,np.float32), np.ones(3,np.float32))
    manifest = {'architecture':'cf_mlp', 'seed':cfg['seed'], 'configuration':cfg,
                'objective':'acceleration MSE + normalized gap/speed rollout MSE',
                'early_stopping':'mean full-chunk validation gap RMSE, warmup30, per controller',
                'steps_per_epoch_rule':'min(ceil(type train rows/batch_size),300), matching upstream',
                'normalization':'independent per-type train-only, folded into first layers for replay',
                'python':platform.python_version(), 'torch':torch.__version__,
                'device':device, 'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,
                'status':'running', 'test_used_for_selection':False, 'controllers':{}}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    begin = time.perf_counter()
    for c, typ in enumerate(TYPES):
        tr = data['train']['frame']
        tr = tr[tr.controller_type == typ]
        va = data['val']['frame']
        va = va[va.controller_type == typ]
        if not len(tr) or not len(va):
            raise ValueError(f'Missing train/validation for {typ}')
        x = torch.as_tensor(tr[['gap','dv','v']].to_numpy(np.float32), device=device)
        y = torch.as_tensor(tr.a.to_numpy(np.float32), device=device)
        mean = x.mean(0)
        scale = x.std(0, correction=0).clamp_min(1e-5)
        train_bank, val_bank = segment_bank(tr), segment_bank(va)
        rng = np.random.default_rng(cfg['seed'])
        generator = torch.Generator(device=device).manual_seed(cfg['seed'])
        torch.manual_seed(cfg['seed'])
        net = nn.Sequential(nn.Linear(3,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1)).to(device)
        model.nets[c] = net
        opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        best, bad, history, start_epoch = float('inf'), 0, [], 0
        type_path = out/typ.lower()
        type_path.mkdir(exist_ok=True)
        if (type_path/'last.pt').exists():
            ck = torch.load(type_path/'last.pt', map_location=device, weights_only=False)
            net.load_state_dict(ck['net'])
            opt.load_state_dict(ck['optimizer'])
            rng.bit_generator.state = ck['numpy_rng']
            generator.set_state(ck['torch_rng'].cpu())
            best, bad, history, start_epoch = ck['best'], ck['bad'], ck['history'], ck['epoch']+1
        steps = min(math.ceil(len(x)/cfg['batch_size']), steps_cap)
        if start_epoch == 0:
            net.eval()
            with torch.no_grad():
                initial_gap, _ = full_validation(net,val_bank,mean,scale,device)
            best = float(initial_gap)
            initial = {'net':net.state_dict(), 'optimizer':opt.state_dict(), 'numpy_rng':rng.bit_generator.state,
                       'torch_rng':generator.get_state(), 'mean':mean.detach().cpu(), 'scale':scale.detach().cpu(),
                       'best':best, 'bad':0, 'history':[], 'epoch':-1}
            torch.save(initial,type_path/'best.pt')
        for epoch in range(start_epoch, epochs):
            tick = time.perf_counter()
            net.train()
            losses, accelerations, rollouts = [], [], []
            order = torch.randperm(len(x), device=device, generator=generator)[:steps*cfg['batch_size']]
            for step in range(steps):
                ix = order[step*cfg['batch_size']:(step+1)*cfg['batch_size']]
                acc_loss = (predict(net,x[ix],mean,scale)-y[ix]).square().mean()
                seg = sample_segments(train_bank, cfg['rollout_segments'], rng, device)
                roll_loss, _, _ = rollout_losses(net,seg,mean,scale)
                loss = cfg['acc_weight']*acc_loss+cfg['rollout_weight']*roll_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Nonfinite baseline5 training loss for {typ}')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['grad_clip'],error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss.detach()))
                accelerations.append(float(acc_loss.detach()))
                rollouts.append(float(roll_loss.detach()))
            net.eval()
            with torch.no_grad():
                val_gap, val_speed = full_validation(net,val_bank,mean,scale,device)
                vx = torch.as_tensor(va[['gap','dv','v']].to_numpy(np.float32),device=device)
                vy = torch.as_tensor(va.a.to_numpy(np.float32),device=device)
                val_acc = float((predict(net,vx,mean,scale)-vy).square().mean())
            val = float(val_gap)
            if not np.isfinite(val):
                raise FloatingPointError('Nonfinite baseline5 validation gap RMSE')
            row = {'epoch':epoch, 'train_total':float(np.mean(losses)),
                   'train_acc_mse':float(np.mean(accelerations)), 'train_rollout':float(np.mean(rollouts)),
                   'val_gap_rmse_m':val, 'val_speed_rmse_mps':float(val_speed), 'val_acc_mse':val_acc,
                   'seconds':time.perf_counter()-tick}
            history.append(row)
            improved = val < best-1e-8
            if improved:
                best, bad = val, 0
            else:
                bad += 1
            ck = {'net':net.state_dict(), 'optimizer':opt.state_dict(), 'numpy_rng':rng.bit_generator.state,
                  'torch_rng':generator.get_state(), 'mean':mean.detach().cpu(), 'scale':scale.detach().cpu(),
                  'best':best, 'bad':bad, 'history':history, 'epoch':epoch}
            torch.save(ck, type_path/'last.pt')
            if improved:
                torch.save(ck, type_path/'best.pt')
            (type_path/'history.json').write_text(json.dumps(history,indent=2))
            print(json.dumps({'controller':typ, **row}),flush=True)
            if bad >= cfg['patience']:
                break
        ck = torch.load(type_path/'best.pt',map_location='cpu',weights_only=False)
        net.cpu()
        net.load_state_dict(ck['net'])
        # Fold each controller's own normalization into its first affine layer. Replay's
        # common CFMLP input is [s,v,-dv] with mean=0, scale=1; predictions are identical.
        local_mean = ck['mean'][[0,2,1]]*torch.tensor([1.,1.,-1.])
        local_scale = ck['scale'][[0,2,1]]
        with torch.no_grad():
            weight = net[0].weight.clone()
            net[0].weight.copy_(weight/local_scale)
            net[0].bias.sub_(weight@(local_mean/local_scale))
        manifest['controllers'][typ] = {'train_rows':len(tr), 'validation_rows':len(va),
            'epochs_completed':len(history), 'best_val_gap_rmse_m':best,
            'mean':ck['mean'].tolist(), 'scale':ck['scale'].tolist(), 'steps_per_epoch':steps}
    result = {'architecture':'cf_mlp', 'model':model.state_dict(), 'mean':np.zeros(3,np.float32),
              'scale':np.ones(3,np.float32), 'hidden':64, 'manifest':manifest}
    torch.save(result,out/'best.pt')
    manifest.update(status='completed', runtime_seconds=time.perf_counter()-begin)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    test = data['events'][data['events'].split == 'test']
    pred = replay_events(model, data['pairs'], test)
    pred.to_json(out/'predictions.json',orient='records',indent=2)
    summary, _ = score_available(pred,test)
    (out/'evaluation.json').write_text(json.dumps(summary,indent=2,default=str))
    return model,out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir')
    p.add_argument('--device')
    p.add_argument('--epochs',type=int)
    p.add_argument('--steps-cap',type=int)
    a = p.parse_args()
    train_baseline5(out_dir=a.out_dir,device=a.device,epochs=a.epochs,steps_cap=a.steps_cap)


if __name__ == '__main__':
    main()
