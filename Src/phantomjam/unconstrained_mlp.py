"""Registered Baseline 5: unconstrained cf-stability MLP, 3 -> 64 -> 64 -> 1, tanh, linear output.

No sign constraints and no monotonicity (Configs/baselines.toml, [baseline5_cf_stability_mlp.model]).
The forward pass takes raw pair-table inputs [gap, dv, v] with dv = v_lead - v (our convention), the
same layout as MonotoneAccelerationMLP. The release convention dv = v - v_lead is applied here, on the
way in, after standardisation of the raw columns. Inputs are standardised with training-split statistics.
"""
import torch
import torch.nn as nn


class UnconstrainedAccelerationMLP(nn.Module):
    def __init__(self, input_mean, input_std):
        super().__init__()
        mean = torch.as_tensor(input_mean, dtype=torch.float32)
        std = torch.as_tensor(input_std, dtype=torch.float32)
        if mean.shape != (3,) or std.shape != (3,):
            raise ValueError("input_mean and input_std must have 3 values")
        if not torch.all(std > 0):
            raise ValueError("All input standard deviations must be positive")
        self.register_buffer("input_mean", mean)
        self.register_buffer("input_std", std)
        self.net = nn.Sequential(
            nn.Linear(3, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1),
        )

    def transform_inputs(self, x):
        z = (x - self.input_mean) / self.input_std            # columns: gap, dv, v
        # release order and sign: (gap, speed, dv_release = v - v_lead = -dv)
        return torch.stack([z[..., 0], z[..., 2], -z[..., 1]], dim=-1)

    def forward(self, x):
        return self.net(self.transform_inputs(x)).squeeze(-1)
