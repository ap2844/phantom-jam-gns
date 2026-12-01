# Stage 9 / Task 1: local-GPU (WSL) torch verification of U-roll and V-ft

Torch 2.14.1+cu130, RTX 5070, float32 (TF32 off). U-roll-T (5 seeds x 3 types = 15 nets) and V-ft-T (5 x 3 x 4 vehicles = 60 nets) were
each trained as ONE batched ensemble (parameters stacked over a model axis, bmm, per-model sampling, per-model grad clip, Adam, a CUDA graph
per training step). Wall time: U-roll-T 5.1 min, V-ft-T 2.6 min (HPC Stage 8 plan: hours of sequential fits). Code: `Src/phantomjam/stage9/engine.py`,
`train_task1.py`. Exported in the stage8 npz layout; evaluated locally in numpy with the canonical replay (`stage8.import_eval --out Results/stage9`;
full tables in `STAGE8_REPORT.md`, `summary.csv`, `agreement.csv`, `paired_summary.csv`, `dhat_agreement.csv`).
(The "wall_h" column in STAGE8_REPORT.md sums the shared batched wall time per net and is meaningless here.)

## Engine correctness (WSL, `check_engine.py`)
Batched engine vs the Stage-8 single-model torch reference on identical batches/segments: acc loss, rollout loss and all parameter gradients agree to
<= 5.6e-7 relative (float32); validation losses (acc and rollout) identical to 6 digits.

## Results (pooled Spearman; per-seed mean [min,max]; ens = seed-mean ensemble)
| | dev seeds | dev ens | test seeds | test ens / MAE |
|---|---|---|---|---|
| U-roll-T (torch) | .819 [.798,.843] | .824 | .868 [.844,.886] | .880 / .0431 (seed mean) |
| U-roll (numpy) | .820 [.795,.836] | .831 | .877 [.863,.892] | .893 / .0421 |
| V-ft-T (torch) | .947 [.935,.957] | .954 | .907 [.887,.919] | .918 / .0309 |
| V-ft (numpy) | .945 [.934,.954] | .953 | .919 [.901,.932] | .929 / .0291 |

Torch seed-mean Spearman lies inside the numpy seed range for overall dev and test (U-roll and V-ft). Per-controller test ACC-max (8 pairs) and V-ft human
differ more (torch ACC-max U-roll .571 vs numpy .810; seed spread there is very wide, 8 pairs) - these are outside the numpy seed range.
Seed-matched per-pair D_hat Pearson: .89-.99 per seed, .993 (U-roll) / .991 (V-ft) for ensembles.

Paired event bootstrap (ensemble difference [95% CI]):
- V-ft-T - V-ft numpy: dev +.001 [-.006,.007]; test -.011 [-.026,-.003]; MAE test +.0024 [+.0012,+.0036] (slightly worse).
- U-roll-T - U-roll numpy: dev -.007 [-.030,.011]; test -.013 [-.025,-.001].
- **V-ft-T - cf-stability MLP (test): +.039 [.006,.060], MAE -.019 [-.026,-.012]** (numpy V-ft - cf was +.050 [.022,.072], MAE -.022): same sign, comparable size.
- V-ft-T - U-roll-T: dev +.130 [.065,.207]; test +.038 [.013,.058] (numpy: +.122 dev, +.036 test).
- U-roll-T - cf (test): +.001 [-.019,.017] (numpy U-roll - cf +.014).

## Verdict
Acceptance met: torch U-roll-T / V-ft-T pooled dev and test Spearman are within the numpy seed spread, and V-ft-T - cf has the same sign and comparable size.
Caveat: the torch ensembles are a consistent ~.01 lower on test than the numpy ones (CIs just below 0 for the ensemble difference; RNG streams / init differ by
construction, so this is within-implementation variance, not a bug indicated by the engine check). The V-ft effect (vehicle fine-tune) replicates independently.

Deviations: batch/segment sampling uses one device generator with independent draws per model (not per-model numpy streams); init = nn.Linear default with seeds
10*seed+type for U-roll-T; V-ft-T slot RNG = shared generator (not seed+1000*(veh+1)); stopped models keep training inside the batch but the best checkpoint is frozen at
the stopping epoch (equivalent).
