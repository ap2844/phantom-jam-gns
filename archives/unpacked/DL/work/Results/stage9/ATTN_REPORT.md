# Stage 9 / Task 2: transformer falsification test (T-attn30, T-attn30-novehicle)

Model: causal transformer over the last L=30 samples (3 s) of standardised [gap, dv, -v]; token = Linear(3,32) + learned positional (30x32) [+ learned vehicle
embedding (4x32) added to every token]; 2 pre-LN blocks (2 heads, d=32, FF 64, tanh-GELU); LN + linear head on the last position -> acceleration.
**Parameters: 18,401 (T-attn30), 18,273 (novehicle) per net** (one net per controller type, 5 seeds). Loss = acc MSE on teacher-forced recorded windows
(rows with 29 contiguous recorded predecessors) + rollout loss with the window filled by simulated states (29 recorded prehistory samples, then simulated; Stage-2
U-hist30 semantics). lr 1e-3, clip 10, Adam, patience 10, selection on val_total. Evaluation: Stage-2 stateful canonical replay (unchanged) with a numpy
float32 forward of the exported net (`attn_np.py`; torch vs numpy forward max |diff| 3.3e-7 on random windows).

Compute deviation (cost: ~16 s/step for the Stage-1 batch on the GPU): batch 1024 acc rows (not 4096), 64 rollout segments (not 256), 150 steps/epoch (not 300),
max 80 epochs. Training 47 min (T-attn30) and 56 min (novehicle), 15 nets batched each. Hyperparameters were NOT tuned (single run, lr 1e-3).

| Config | dev ens pooled | dev paired vs V-ft ens | test ens pooled / MAE | test seeds |
|---|---|---|---|---|
| V-ft (numpy, ref) | .953 | - | .929 / .027 | .901-.932 |
| T-attn30 | **.955** | +.002 [-.023,+.025] | .520 / .059 (human -.29, ACC-min .907, ACC-max .929) | .457 .479 .926 .762 .832 |
| T-attn30-novehicle | .865 | -.088 [-.168,-.027] | .875 / .059 (human -.03) | .875 .434 .804 .854 .863 |

Pre-declared rule (dev ens >= V-ft + .02 and paired CI lower > -.01): **T-attn30 does NOT advance** (diff +.002, lower bound -.023); novehicle does not either.
Test (not used to decide): T-attn30 test ens .520 vs V-ft .929 (paired -.409 [-.441,-.363]): the human-controller nets are unstable in closed loop
(test human speed RMSE ~2-3 m/s, 8-10 non-positive-gap/still-falling trajectories), while ACC-min/ACC-max are good. Dev ensembles are in-sample for the acceleration objective.
Conclusion: negative comparator result - long-history attention matches V-ft on dev but does not generalise to the held-out test blocks (human) and removing the vehicle
token loses ~.09 dev Spearman (vehicle identity, not history, carries the gain).

Files: summary_attn_v.csv, paired_attn_v.csv, decision_attn_v.json, EVAL_attn_v.md (and *_attn_nv.*), runs/T-attn30*, logs/.

