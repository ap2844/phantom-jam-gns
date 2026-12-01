
import torch
import torch.nn.functional as F

from phantomjam.monotone_mlp import MonotoneAccelerationMLP


def test_monotonicity():
    torch.manual_seed(42)

    model = MonotoneAccelerationMLP(
        input_mean=[20.0, 0.0, 25.0],
        input_std=[5.0, 3.0, 8.0]
    )

    # Columns: gap, relative speed, follower speed
    x = torch.tensor(
        [
            [15.0,  2.0, 20.0],
            [25.0, -1.0, 30.0],
            [10.0,  0.5, 15.0],
            [30.0, -2.0, 35.0],
            [20.0,  1.0, 25.0],
        ],
        dtype=torch.float32,
        requires_grad=True
    )

    acceleration = model(x)

    # Compute derivatives of acceleration w.r.t. each input.
    gradients = torch.autograd.grad(
        outputs=acceleration.sum(),
        inputs=x
    )[0]

    ds = gradients[:, 0]
    d_delta_v = gradients[:, 1]
    dv = gradients[:, 2]

    tolerance = 1e-7

    # Physical sign constraints
    assert torch.all(ds >= -tolerance), \
        "FAILED: acceleration must increase with gap"

    assert torch.all(d_delta_v >= -tolerance), \
        "FAILED: acceleration must increase with relative speed"

    assert torch.all(dv <= tolerance), \
        "FAILED: acceleration must decrease with follower speed"

    # All effective weights must be positive.
    for layer in [
        model.layer1,
        model.layer2,
        model.output_layer
    ]:
        weights = F.softplus(layer.raw_weight)
        assert torch.all(weights > 0)

    # Output must be finite and have the expected shape.
    assert acceleration.shape == (5,)
    assert torch.isfinite(acceleration).all()

    print("All monotonicity tests passed!")
    print("da/ds:", ds.detach())
    print("da/d(delta_v):", d_delta_v.detach())
    print("da/dv:", dv.detach())


if __name__ == "__main__":
    test_monotonicity()
