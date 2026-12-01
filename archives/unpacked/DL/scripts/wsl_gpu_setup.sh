#!/usr/bin/env bash
# Install CUDA PyTorch into ~/dl_gpu (WSL) and smoke-test the RTX 5070. Approved by user 2026-12-01.
set -e
~/dl_gpu/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cu130 2>&1 | tail -3
~/dl_gpu/bin/pip install -q numpy pandas pyarrow pytest 2>&1 | tail -3
~/dl_gpu/bin/python - <<'EOF'
import torch, time
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
x = torch.randn(4096, 64, device="cuda")
torch.cuda.synchronize(); t = time.time()
for _ in range(100): y = torch.tanh(x @ torch.randn(64, 64, device="cuda"))
torch.cuda.synchronize(); print("ok", round(time.time() - t, 4), "s")
EOF
