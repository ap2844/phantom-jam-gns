# Stage 6 report — vehicle-conditioned models (AstaZero only), PART 1: full-data fits (2026-12-01)

Each AstaZero platoon is 4 commercial cars (Audi A6, BMW X5, Mercedes A-Class, Tesla Model 3), each with its own ACC
firmware; `follower_vehicle` is known before any event (no leakage). Configs (unconstrained, acc + rollout, 5 seeds):
V-roll = 12 independent nets (type × vehicle); V-emb = per-type net + vehicle one-hot (4,737 p);
V-ft = Stage-1 U-roll type net fine-tuned per vehicle (≤30 ep, pat 5, lr 3e-4).

| Config (ensemble) | dev pooled | test pooled / MAE | test ACC-min | test human | test ACC-max | test non-pos-gap (seeds) |
|---|---|---|---|---|---|---|
| U-roll (ref) | .831 | .893 / .040 | .810 | .903 | .857 | 0,1,0,0,2 |
| **V-ft** | **.953** | **.929 / .027** | .871 | .924 | .976 | 0,1,0,0,1 |
| V-emb | .948 | .921 / .031 | .880 | .900 | .976 | 0,2,6,3,0 |
| V-roll | .921 | .766 / .047 | .747 | .456 | 1.000 | 4–5 each |
| cf-stability MLP (stored, unpaired) | — | .879 / .048 | .828 | .941 | .714 | 0 |

Paired event bootstrap, ensemble − U-roll ensemble:
- V-ft: dev +.122 [.063,.197]; **test +.036 [.013,.059]**; test ACC-min +.061 [.020,.104]; test MAE −.013 [−.018,−.009].
- V-emb: dev +.117 [.065,.180]; test +.028 [.004,.050]; MAE −.009 [−.013,−.005] — but more non-positive gaps.
- V-roll: test −.127 [−.191,−.075] (per-vehicle nets overfit human data: 4 human train events per vehicle).

Pre-declared dev rule (STAGE1_PLAN.md): V-ft and V-emb advance (dev ≥ +.02, CI lo > −.01, MAE better);
V-ft also satisfies the feasibility clause (non-pos-gap total 2 vs U-roll 3); V-emb fails it (11 vs 3).

## Update 2026-12-01: blocker B1 resolved — paired vs the VERIFIED cf-stability MLP
Source: HPC `~/phantom-jam-gns/Results/runs/baseline5_cf_stability_mlp/` (copied read-only to
`work/Inputs/hpc_runs/`, predictions → `work/Inputs/cf_baseline_predictions.json`; its evaluation.json reproduces the stored
.8788/.0484 exactly). Output: `paired_vs_cf_baseline.json`.

| Test (84 pairs) | V-ft ens | V-emb ens | U-roll ens | cf-MLP (verified) |
|---|---|---|---|---|
| Spearman | .929 | .921 | .893 | .879 |
| MAE | .027 | .031 | .040 | .048 |
| non-positive-gap trajectories | 1 | 6 | 2 | 16 |
| mean speed RMSE / gap RMSE | .39 / 2.8 m | — | .47 / 3.4 m | .57 / 10.7 m |

Paired (V-ft ens − cf): overall **+.050 [.022, .072]**, MAE **−.022 [−.029, −.015]**; ACC-min +.049 [.002, .091];
ACC-max +.262 [.000, .400]; human −.018 [−.077, .143]. Per seed: Spearman diff +.049, +.022, +.053, +.044, +.034
(CI > 0 for seeds 0, 2, 3); MAE CI < 0 for all five seeds. U-roll ens − cf: +.014 [−.006, .029] (our reproduction ≈ cf).

PENDING before any claim: (1) LORO CV-dev of V-ft/V-emb/V-roll (running); (2) extra-training confound
control U-ft / U-ft-x4 (same fine-tuning without the vehicle split; Stage 7); (3) cf GRU/LSTM comparators (Stage 5).
