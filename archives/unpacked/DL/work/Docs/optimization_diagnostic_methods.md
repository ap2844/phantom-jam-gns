# Optimization diagnostic methods

This is an exploratory readout of recorded training, not a change to training,
noise, labels, replay or registered pass rules. It is motivated by corrected-noise
runs selecting the checkpoint after the first completed epoch (`epoch=0`).
That checkpoint is **not the untrained initialization**.

Run on a preserved pilot directory, then on the complete fixed-budget directory:

```
python -m phantomjam.diagnose_optimization --runs-root Results/runs --out-dir Results/diagnostics/optimization/pilot --train-samples 4096 --val-samples 8192
```

Use `--max-runs 1` for an execution check or `--modes corrected,plain` to restrict
the diagnostic population. Neither option changes experiments or selects models.
Use a distinct output directory for each preserved artifact version.

## Fixed samples and no test selection

The same fixed training and validation row indices are sampled without replacement
for all runs (NumPy seeds 20261127 and 20261128). `samples.json` records indices,
hashes and controller counts. Only training/validation arrays enter diagnostics.
The existing data loader constructs the registered split and internal train-only
validation blocks; diagnostic code does not use its test array or any test outcome.

## Initialization, selected and final stages

Initialization uses the recorded run seed, checkpoint means/scales, hidden width
and the original CPU model constructor. In training, `torch.manual_seed(seed)`
precedes model construction and no intervening data operation draws Torch random
numbers. Construction happens on the CPU before moving to the GPU. Reconstruction
uses a forked RNG context so it cannot alter the caller's random stream. A
known-answer test verifies exact constructor-state reproduction and RNG isolation.

There is no archived initialization checkpoint, so historical bitwise identity
cannot be independently established from an observed initial state. Differences
in source versions or Torch RNG implementations would limit that reconstruction.
The stage state hash is recorded. `best.pt` supplies the selected checkpoint;
`last.pt` supplies the last executed epoch. Missing files are explicitly reported.
No checkpoint is modified, no optimizer is run and no parameters are selected here.

## Measurements

For every stage, split and controller (plus pooled samples), report:

- Clean acceleration MSE and MSE under the run's input corruption/target correction.
- Means, population variances and fixed quantiles of observed acceleration,
  intervened targets, and predictions from clean/corrupted inputs.
- Full un-clipped parameter-gradient L2 norms, maximum absolute gradients,
  nonfinite flags, and clean/intervened gradient cosine.
- Hidden-layer preactivation and tanh-activation distributions, fractions with
  absolute activation above 0.95 and 0.99, and mean tanh derivative.
- Autograd physical-unit distributions of `f_s`, `f_dv` and `f_v` at the sampled
  clean recorded states. These are not restricted to equilibria and therefore
  are not equilibrium stability-margin estimates.

Diagnostic random walks use the same five-step operator and stationary final
velocity intensity as training. CPU seeds are `run_seed+2000` for training samples
and `run_seed+102000` for validation samples. Standard-normal draws match across
arms and stages at a fixed run seed; changing eta only rescales them. CPU draws
are **not claimed to replay the historical CUDA RNG draws**. Target correction
uses the recorded alpha and eta, not a newly fitted parameter.

The complete saved scalar histories retain training MSE, sampled clean-training
MSE, clean validation MSE and recorded training gradient norm across early and
late epochs. The recorded training gradient is the final batch's pre-clipping
norm in that epoch, not an epoch average. Diagnostic gradients are new gradients
on the fixed sample and are labelled separately.

## Limits of inference

Epoch-by-epoch activation, output and derivative histories were not saved and
cannot be reconstructed. Only seeded initialization, selected checkpoint and
last executed checkpoint are characterized. Saturation, prediction-variance loss
or conflicting clean/corrected gradients can identify optimization/fit problems;
none alone proves that the physical target-correction mechanism explains replay
false stability. A selected early checkpoint may be a poor physical simulator
even when it minimizes the unchanged clean-validation criterion.
