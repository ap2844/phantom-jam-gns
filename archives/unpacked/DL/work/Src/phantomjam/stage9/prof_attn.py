import sys, time
import torch
from phantomjam.stage9 import engine as E
from torch.profiler import profile, ProfilerActivity
dev = torch.device("cuda")
M, N, L = 5, 4096, 30
model = E.TransformerEns(L=L)
P = {k: v.cuda().requires_grad_() for k, v in model.init_params(list(range(M))).items()}
z = torch.randn(M, N, L, 3, device=dev)
veh = torch.randint(0, 4, (M, N), device=dev)
for _ in range(2):
    model.pred(P, z, veh).sum().backward()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    model.pred(P, z, veh).sum().backward()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=14, max_name_column_width=60))
