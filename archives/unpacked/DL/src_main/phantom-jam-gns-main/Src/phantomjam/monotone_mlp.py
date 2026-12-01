
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositiveLinear(nn.Module):
    """
    Linear layer whose weights are always positive.

    We learn unrestricted raw parameters, then apply softplus:
        effective_weight = softplus(raw_weight)

    Biases are not constrained.
    """

    def __init__(self, in_features, out_features):
        super().__init__()

        self.raw_weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Initialize effective weights to small positive values.
        # This helps avoid immediate tanh saturation.
        with torch.no_grad():
            effective_weight = torch.empty(
                out_features, in_features
            ).uniform_(0.0, 1.0 / in_features)

            # Inverse softplus: log(exp(y) - 1)
            self.raw_weight.copy_(
                torch.log(torch.expm1(effective_weight))
            )

    def forward(self, x):
        weight = F.softplus(self.raw_weight)
        return F.linear(x, weight, self.bias)


class MonotoneAccelerationMLP(nn.Module):
    """
    Predicts acceleration from raw inputs ordered as:
        [gap, relative_speed, follower_speed]

    Required derivative signs:
        da/dgap >= 0
        da/drelative_speed >= 0
        da/dfollower_speed <= 0
    """

    def __init__(self, input_mean, input_std):
        super().__init__()

        mean = torch.as_tensor(input_mean, dtype=torch.float32)
        std = torch.as_tensor(input_std, dtype=torch.float32)

        if mean.shape != (3,) or std.shape != (3,):
            raise ValueError("input_mean and input_std must have 3 values")

        if not torch.all(std > 0):
            raise ValueError("All input standard deviations must be positive")

        # These are fixed preprocessing statistics, not trainable parameters.
        self.register_buffer("input_mean", mean)
        self.register_buffer("input_std", std)

        self.layer1 = PositiveLinear(3, 64)
        self.layer2 = PositiveLinear(64, 64)

        # Positive output weights; output bias remains unrestricted.
        self.output_layer = PositiveLinear(64, 1)

    def transform_inputs(self, x):
        # Standardize using training-set statistics.
        z = (x - self.input_mean) / self.input_std

        # Flip follower-speed direction:
        # increasing transformed -v means decreasing original v.
        z_transformed = torch.stack(
            [z[..., 0], z[..., 1], -z[..., 2]],
            dim=-1
        )

        return z_transformed

    def forward(self, x):
        x = self.transform_inputs(x)

        x = torch.tanh(self.layer1(x))
        x = torch.tanh(self.layer2(x))

        acceleration = self.output_layer(x)

        return acceleration.squeeze(-1)


class ControllerModels(nn.Module):
    """
    Holds one independent acceleration model per controller group.
    """

    def __init__(self, input_statistics):
        super().__init__()

        required = {"human", "ACC-min", "ACC-max"}

        if set(input_statistics.keys()) != required:
            raise ValueError(
                f"Expected exactly these controller keys: {required}"
            )

        self.models = nn.ModuleDict({
            name: MonotoneAccelerationMLP(
                input_mean=input_statistics[name]["mean"],
                input_std=input_statistics[name]["std"]
            )
            for name in sorted(required)
        })

    def forward(self, x, controller_type):
        if controller_type not in self.models:
            raise ValueError(
                f"Unknown controller type: {controller_type}"
            )

        return self.models[controller_type](x)
