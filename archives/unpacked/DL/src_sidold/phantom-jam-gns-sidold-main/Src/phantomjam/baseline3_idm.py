"""Registered per-type IDM differential-evolution calibration on training-chunk speed RMSE."""
import argparse
import json
import time
import ctypes
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import differential_evolution
from phantomjam.config import load_config, repo_root
from phantomjam.learn_data import load_learning_data, TYPES
from phantomjam.replay import replay_events
from phantomjam.assess import score_available

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        return lambda f: f


@njit(cache=True)
def rollout_sse(params, vl, xl, observed, gap0, lengths):
    """Pooled speed RMSE including every sample of every original training chunk."""
    v0, T, s0, a, b = params
    total, count = 0., 0
    for j in range(len(lengths)):
        v = observed[j, 0]
        x = xl[j, 0]-gap0[j]
        count += 1
        for k in range(lengths[j]-1):
            gap = xl[j, k]-x
            # The IDM formula is singular at zero spacing. A 1 mm numerical denominator
            # leaves collision trajectories penalized by their full speed error.
            den = max(gap, .001)
            star = s0+max(0., v*T+v*(v-vl[j, k])/(2*np.sqrt(a*b)))
            acc = a*(1-(v/v0)**4-(star/den)**2)
            v = max(0., v+.1*acc)
            x += .1*v
            error = v-observed[j, k+1]
            total += error*error
            count += 1
    return np.sqrt(total/count)


def chunk_arrays(frame):
    chunks = [b.sort_values('t') for _, b in frame.groupby('chunk_id', observed=True)]
    lengths = np.array([len(b) for b in chunks], dtype=np.int64)
    if not len(lengths):
        raise ValueError('No training chunks for IDM')
    length = int(lengths.max())
    vl, xl, observed = [np.zeros((len(chunks), length), dtype=np.float64) for _ in range(3)]
    gap = np.empty(len(chunks))
    for j, b in enumerate(chunks):
        n = len(b)
        if not np.allclose(np.diff(b.t), .1, atol=1e-5):
            raise ValueError('Noncontiguous training chunk')
        vl[j, :n], xl[j, :n], observed[j, :n] = b.v_lead, b.x_lead, b.v
        gap[j] = b.gap.iloc[0]
    return vl, xl, observed, gap, lengths


def objective_backend(arrays, out):
    """Compile the same scalar objective with the host C++ compiler when Numba is absent."""
    if hasattr(rollout_sse, 'py_func'):
        return lambda p: rollout_sse(p, *arrays), 'numba'
    compiler = shutil.which('g++')
    if compiler and sys.platform != 'win32':
        native = out/'_native'
        native.mkdir(exist_ok=True)
        cpp, so = native/'idm_objective.cpp', native/'idm_objective.so'
        cpp.write_text(r'''
#include <cmath>
#include <cstdint>
extern "C" double rmse(const double* p,const double* vl,const double* xl,const double* obs,
 const double* gap,const int64_t* lengths,int64_t n,int64_t width){
 double total=0; int64_t count=0;
 for(int64_t j=0;j<n;++j){double v=obs[j*width],x=xl[j*width]-gap[j]; ++count;
  for(int64_t k=0;k<lengths[j]-1;++k){int64_t q=j*width+k;
   double den=std::fmax(xl[q]-x,0.001);
   double star=p[2]+std::fmax(0.0,v*p[1]+v*(v-vl[q])/(2*std::sqrt(p[3]*p[4])));
   double ratio=v/p[0]; double acc=p[3]*(1-ratio*ratio*ratio*ratio-(star/den)*(star/den));
   v=std::fmax(0.0,v+0.1*acc); x+=0.1*v;
   double err=v-obs[q+1]; total+=err*err; ++count;
  }
 }
 return std::sqrt(total/count);
}
''', encoding='utf-8')
        subprocess.run([compiler, '-O3', '-shared', '-fPIC', str(cpp), '-o', str(so)], check=True,
                       capture_output=True)
        lib = ctypes.CDLL(str(so))
        fn = lib.rmse
        ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        iptr = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
        fn.argtypes = [ptr, ptr, ptr, ptr, ptr, iptr, ctypes.c_int64, ctypes.c_int64]
        fn.restype = ctypes.c_double
        vl, xl, obs, gap, lengths = [np.ascontiguousarray(a) for a in arrays]
        def objective(p):
            return fn(np.ascontiguousarray(p,dtype=np.float64), vl, xl, obs, gap, lengths,
                      len(lengths), vl.shape[1])
        probe = np.array([30.,1.5,2.,1.,1.5])
        expected, actual = rollout_sse(probe,*arrays), objective(probe)
        if not np.isclose(expected,actual,rtol=1e-11,atol=1e-11):
            raise ArithmeticError(f'Compiled IDM objective differs: {expected} vs {actual}')
        return objective, 'cpp_verified_against_python'
    return lambda p: rollout_sse(p,*arrays), 'python'


class IDM(torch.nn.Module):
    def __init__(self, fitted):
        super().__init__()
        self.register_buffer('params', torch.tensor([fitted[t]['parameters'] for t in TYPES], dtype=torch.float32))
    def forward(self, x, c):
        p = self.params[c]
        s, dv, v = x.unbind(-1)
        v0, T, s0, a, b = p.unbind(-1)
        star = s0+torch.clamp_min(v*T-v*dv/(2*torch.sqrt(a*b)), 0)
        return a*(1-(v/v0)**4-(star/torch.clamp_min(s, .001))**2)


def fit_idm(data=None, out_dir=None):
    data = data or load_learning_data()
    cfg = load_config('Configs/baselines.toml')['baseline3_idm']
    bounds = [cfg['bounds'][p] for p in ('v0_mps','T_s','s0_m','a_mps2','b_mps2')]
    out = Path(out_dir or repo_root()/'Results/runs/baseline3_idm')
    out.mkdir(parents=True, exist_ok=True)
    fitted = {}
    for typ in TYPES:
        saved = out/f'{typ.lower()}_fit.json'
        if saved.exists():
            fitted[typ] = json.loads(saved.read_text())
            continue
        frame = data['pairs']
        train = frame[(frame.registered_split == 'train') & (frame.controller_type == typ)]
        arrays = chunk_arrays(train)
        history = []
        begin = time.perf_counter()
        objective, backend = objective_backend(arrays, out)
        def callback(xk, convergence):
            history.append({'generation':len(history)+1, 'best_parameters':xk.tolist(),
                            'speed_rmse':float(objective(xk)), 'convergence':float(convergence)})
            (out/f'{typ.lower()}_de_history.json').write_text(json.dumps(history, indent=2))
        # All scipy differential_evolution defaults retained, including polish, tol and population.
        result = differential_evolution(objective, bounds, seed=cfg['optimizer_seed'], callback=callback)
        p = result.x
        fitted[typ] = {'parameters':p.tolist(), 'parameter_names':['v0_mps','T_s','s0_m','a_mps2','b_mps2'],
                       'train_speed_rmse':float(result.fun), 'n_train_rows':len(train),
                       'n_chunks':len(arrays[-1]), 'seconds':time.perf_counter()-begin,
                       'objective_backend':backend,
                       'converged':bool(result.success), 'message':str(result.message),
                       'generations':int(result.nit), 'evaluations':int(result.nfev),
                       'at_bound':[bool(np.isclose(x,lo,atol=1e-4) or np.isclose(x,hi,atol=1e-4)) for x,(lo,hi) in zip(p,bounds)]}
        saved.write_text(json.dumps(fitted[typ], indent=2))
        print(json.dumps({'controller':typ, **fitted[typ]}), flush=True)
    (out/'fit.json').write_text(json.dumps(fitted, indent=2))
    model = IDM(fitted)
    test = data['events'][data['events'].split == 'test']
    pred = replay_events(model, data['pairs'], test)
    pred.to_json(out/'predictions.json', orient='records', indent=2)
    summary, _ = score_available(pred, test)
    (out/'evaluation.json').write_text(json.dumps(summary, indent=2, default=str))
    return model, fitted, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir')
    a = p.parse_args()
    fit_idm(out_dir=a.out_dir)


if __name__ == '__main__':
    main()
