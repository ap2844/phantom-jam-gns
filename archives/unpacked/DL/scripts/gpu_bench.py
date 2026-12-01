import time, torch
x = torch.randn(4096, 64, device="cuda"); w = torch.randn(64, 64, device="cuda")
for r in range(3):
    torch.cuda.synchronize(); t = time.time()
    for _ in range(1000):
        y = torch.tanh(x @ w)
    torch.cuda.synchronize(); print("round", r, round(time.time() - t, 4), "s per 1000 matmul+tanh")
