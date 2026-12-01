"""Numpy forward (attn_np) vs torch engine forward on identical raw windows. Runs anywhere torch exists (WSL).
python -m phantomjam.stage9.attn_check <run_dir> <vehicle:0|1>"""
import sys
import numpy as np
import torch
from phantomjam.stage9 import engine as E
from phantomjam.stage9.attn_np import NpTransformer

d, veh = sys.argv[1], bool(int(sys.argv[2]))
z = np.load(d + "/params.npz")
net = NpTransformer(z)
model = E.TransformerEns(L=net.L, vehicle=veh)
P = {k: torch.as_tensor(z[k])[None].cuda() for k in net.p}
rng = np.random.default_rng(0)
n = 64
raw = np.stack([rng.uniform(5, 80, (n, net.L)), rng.normal(0, 1, (n, net.L)), rng.uniform(0, 30, (n, net.L))], -1).astype(np.float32)
vh = rng.integers(0, 4, n)
mean, std = torch.as_tensor(net.mean).cuda()[None], torch.as_tensor(net.std).cuda()[None]
with torch.no_grad():
    t = torch.as_tensor(raw).cuda()[None]
    zz = ((t - mean[:, None, None, :]) / std[:, None, None, :]) * torch.tensor([1.0, 1.0, -1.0]).cuda()
    out = model.pred(P, zz, torch.as_tensor(vh).cuda()[None])[0].cpu().numpy()
ref = net.forward(raw, vh)
print("params", sum(v.size for v in net.p.values()), "max|torch-numpy|", float(np.abs(out - ref).max()), "scale", float(np.abs(out).max()))
