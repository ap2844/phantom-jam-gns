"""WSL: equivalence of the batched engine with the stage-8 single-model torch reference (loss values and gradients)."""
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from phantomjam.stage8 import torch_train as tt
from phantomjam.stage9 import engine as E

torch.backends.cuda.matmul.allow_tf32 = False
dev = torch.device("cuda")
pairs = pd.read_parquet("Data/processed/astazero/pairs.parquet")
ds = tt.build_datasets(pairs)
TY = tt.CONTROLLER_TYPES
slots = [E.SlotData(c, ds[c].train, ds[c].validation, ds[c].input_mean, ds[c].input_std) for c in TY]
pool = E.Pool(slots, dev)
model = E.MLPEns()
slot_of = [0, 1, 2, 1]
seeds = [3, 4, 5, 6]
cfg = dict(tt.UROLL)
ens = E.Ensemble(pool, model, slot_of, cfg, seeds, graph=False)
rows, segs = pool.sample_epoch(ens.slot_of, 1, 4096, 256, ens.gen)
rows, segs = rows[0], segs[0]
acc, roll = ens._train_losses(rows, segs)
total = (acc + roll).sum()
grads = torch.autograd.grad(total, [ens.P[k] for k in ens.P])
worst = 0.0
for m in range(4):
    ref = tt.AccMLP(slots[slot_of[m]].mean, slots[slot_of[m]].std).to(dev)
    ref.load_params(model.export(ens.P, m))
    x = pool.Xtr[rows[m]]
    y = pool.ytr[rows[m]]
    a_ref = F.mse_loss(ref(x), y)
    seg = pool.chunk_cat[segs[m][:, None] + ens.arT]
    r_ref = tt.rollout_loss(ref, seg, slots[slot_of[m]].std)
    (a_ref + r_ref).backward()
    d_acc = abs(float(a_ref) - float(acc[m])) / float(a_ref)
    d_roll = abs(float(r_ref) - float(roll[m])) / float(r_ref)
    gmax = 0.0
    for (k, g), (kk, p) in zip(zip(ens.P, grads), [("W1", ref.fc1.weight), ("b1", ref.fc1.bias), ("W2", ref.fc2.weight),
                                                    ("b2", ref.fc2.bias), ("W3", ref.fc3.weight), ("b3", ref.fc3.bias)]):
        gb = g[m]
        gr = p.grad
        gb = gb.T if gb.dim() == 2 and gb.shape != gr.shape and k.startswith("W") else gb.reshape(gr.shape)
        if k.startswith("W"):
            gb = g[m].T
        gmax = max(gmax, float((gb - gr).abs().max() / (gr.abs().max() + 1e-12)))
    print(f"model {m} acc rel {d_acc:.2e} roll rel {d_roll:.2e} grad rel max {gmax:.2e}")
    worst = max(worst, d_acc, d_roll, gmax)
# validation losses vs reference
acc_v, roll_v = ens.val_losses()
for m in range(4):
    ref = tt.AccMLP(slots[slot_of[m]].mean, slots[slot_of[m]].std).to(dev)
    ref.load_params(model.export(ens.P, m))
    s = tt.Slot("x", ds[TY[slot_of[m]]].train, ds[TY[slot_of[m]]].validation, slots[slot_of[m]].mean, slots[slot_of[m]].std, dev)
    a, r = tt.validation_losses(ref, s, cfg)
    print(f"val model {m}: acc {a:.6f} vs {float(acc_v[m]):.6f} ; roll {r:.6f} vs {float(roll_v[m]):.6f}")
    worst = max(worst, abs(a - float(acc_v[m])) / a, abs(r - float(roll_v[m])) / r)
print("WORST relative diff", worst)
