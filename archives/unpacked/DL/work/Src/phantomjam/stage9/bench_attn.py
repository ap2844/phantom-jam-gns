import sys, time
import pandas as pd, torch
from phantomjam.stage8 import torch_train as tt
from phantomjam.stage9 import engine as E

M = int(sys.argv[1]); B = int(sys.argv[2]); S = int(sys.argv[3])
dev = torch.device("cuda")
ds = tt.build_datasets(pd.read_parquet("Data/processed/astazero/pairs.parquet"))
L = 30
slots = [E.SlotData(c, ds[c].train, ds[c].validation, ds[c].input_mean, ds[c].input_std, L=L) for c in tt.CONTROLLER_TYPES]
pool = E.Pool(slots, dev, L=L)
model = E.TransformerEns(L=L)
cfg = {**tt.UROLL, "batch_size": B, "rollout_segments": S}
ens = E.Ensemble(pool, model, [i % 3 for i in range(M)], cfg, list(range(M)), graph=False)
rows, segs = pool.sample_epoch(ens.slot_of, 3, B, S, ens.gen)
import os
torch.backends.cuda.matmul.allow_tf32 = bool(int(os.environ.get("TF32", "0")))
for part in ("acc", "roll", "step"):
  for rep in range(2):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t = time.time()
    for i in range(3):
        ens.rows_buf.copy_(rows[i]); ens.segs_buf.copy_(segs[i])
        if part == "step":
            ens._step()
        else:
            win = pool.Xtr[ens.rows_buf[..., None] - ens.arL]
            if part == "acc":
                z = ((win - ens.mean[:, None, None, :]) / ens.std[:, None, None, :])
                p = model.pred(ens.P, z, pool.vtr[ens.rows_buf]); p.sum().backward()
            else:
                seg = pool.chunk_cat[ens.segs_buf[..., None] + ens.arT]
                w = torch.full((M, S), 1.0 / S, device=dev)
                r = E.rollout_per_model(model, ens.P, seg, pool.chunk_row_veh[ens.segs_buf], ens.mean, ens.std, w, 30, 80)
                r.sum().backward()
    torch.cuda.synchronize()
    print(part, f"{(time.time() - t) / 3:.3f} s/step", f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)

