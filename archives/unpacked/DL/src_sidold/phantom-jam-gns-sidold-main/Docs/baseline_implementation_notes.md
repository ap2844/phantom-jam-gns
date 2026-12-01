# Baseline implementation notes, before prediction

The registered event, label, split, parameter bounds and scoring rules are unchanged.

IDM calibration uses all original registered training chunks, independently by controller type,
with the pooled speed RMSE from complete semi-implicit replay. SciPy differential evolution
retains its default settings and seed 0. Optional Numba or C++ compilation changes execution speed,
not the objective; C++ is compared with Python before fitting. For nonpositive spacing the IDM denominator is floored at 1 mm because its
formula is singular at zero. Speed is floored at zero. Collisions remain counted in evaluation.

The cf-stability baseline has three independent 64-by-64 tanh networks, each normalized only
on its own training subset. Recorded sign convention is converted to [gap, speed, -dv].
Its 5-second rollout loss is mean squared normalized gap error plus mean squared normalized
speed error. Acceleration MSE remains in (m/s²)²; these terms and weights are explicit.
The memoryless network uses a single-state window. Training uniformly samples recorded window
ends and masks future samples beyond the chunk end, matching the inspected upstream loss.
Validation uses mean per-chunk gap RMSE over the complete closed-loop
remainder following 30 observed samples, independently for each controller type.
Initial weights are eligible for selection. Test data never enters selection.

Acceleration minibatches use shuffled rows without replacement.
The epoch step rule min(ceil(training rows/4096),300) matches the inspected upstream trainer.
The epoch ceiling 100, patience 10, rollout horizon 50, segment count 256, Adam learning rate
0.001, zero weight decay, clipping 10 and seed 0 remain explicit. A baseline whose calibration/training has not finished is pending, never scored
as though its implementation were a result.
