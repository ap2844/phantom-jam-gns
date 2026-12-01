# Stage 0 / 0B report: reconciling the two repos and evaluating Subhi's checkpoints

Date: 2026-11-30. Status: **complete, except one blocker** (B1 below).

This is a new analysis. It does not change the preregistration or amendments 1–3, the v4 extraction, the splits, or any historical result. Every new output is in `work/Results/stage0/`. The pristine extracts `src_sidold/` and `src_main/` have the same tree hashes before and after the run. The committed `work/Results/**` is byte-identical to its state before the run.

## 1. What was verified (main-session review gates)

| Gate | Result |
|---|---|
| G1 Rebuilt data | AstaZero was downloaded from JRC and the rebuild gives 539,147 pair rows and 867 chunks. Events: 59; valid D: 234 (171 growing / 14 dying / 49 unlabelled). Test: 21 events, 84 pairs (63/7/14). `validate_frozen_counts` passes. The regenerated `drop_report.json` and `events_v4/astazero/summary.*` match the committed files once CRLF line endings are normalised. |
| G2 Checkpoint identity | All 15 `.pt` files were read without torch. Each has 4,481 params and softplus-positive `raw_weight`. The signs f_s≥0, f_dv≥0, f_v≤0 hold for all 15. The stored input mean/std match values recomputed from Subhi's train split exactly. Stored `best_validation_loss` was recomputed in numpy with a max relative error of 4.4e-6. This verifies the loader, normalisation, split and data rebuild end to end. |
| G3 Replay | Numpy float32 port of `replay.py::replay_events` (R2, v4). Known-answer tests: 39 of 39 pass. Cross-check: the canonical replay of Subhi's IDM parameters reproduces Siddharth's stored per-type baseline-3 Spearman (ACC-min .652 vs .651, human .738 vs .753, ACC-max −.095 vs −.095). |
| G4 Numbers | I recomputed seed-0 pooled and per-type Spearman and MAE independently from `predictions/subhi_monotone_seed0.csv`. They match the table: .8591 and .0530. |
| G5 Isolation | The tree hashes of `src_sidold` and `src_main` are unchanged. |

## 2. Comparison table (test split, events_v4, 84 required pairs)

Entries are Spearman / MAE. The bracketed range is the 95% event-bootstrap CI, from 1000 resamples stratified by vehicle×setting.

| Model | n finite / required | non-finite | non-positive gap | Pooled | human (16) | ACC-min (60) | ACC-max (8) |
|---|---|---|---|---|---|---|---|
| **Subhi independent monotone + rollout**, seed 0 | 84/84 | 0 | 0 | .859 [.782,.915] / .053 | .885 / .029 | .738 / .059 | .905 / .055 |
| seed 1 | 84/84 | 0 | 0 | .845 / .053 | .865 | .714 | .952 |
| seed 2 | 84/84 | 0 | 0 | .856 / .053 | .885 | .729 | .905 |
| seed 3 | 84/84 | 0 | 0 | .843 / .054 | .885 | .711 | .952 |
| seed 4 | 84/84 | 0 | 0 | .859 / .053 | .865 | .742 | .905 |
| 5-seed mean-D̂ ensemble (secondary) | 84/84 | 0 | 0 | .851 [.768,.910] / .053 | .865 / .029 | .727 / .060 | — |
| Siddharth shared monotone, seeds 0–4 (*stored, not rerun*) | 84/84 | 0 | 0 | .838–.850 / .052–.054 | .909–.929 | .729–.741 | .905–.952 |
| **cf-stability unconstrained MLP** (*stored, not rerun*) | 84/84 | 0 | 0 | **.879 / .048** | **.941** | **.828** | .714 |
| Canonical replay of Subhi's IDM parameters | 84/84 | 0 | 0 | .771 / .116 | .738 | .652 | −.095 |
| Subhi stored IDM (his simulator) | 84/84 | 0 | 0 | .697 / .111 | .976 | .539 | — |
| Subhi stored IDM-AR(1) (his simulator, innovation σ) | 84/84 | 0 | 0 | .097 / .121 | .747 | .281 | — |
| Baseline 1, type only (refit) | 84/84 | — | — | .611 / .264 | — | — | — |
| Baseline 2, short gap (refit) | 84/84 | — | — | .443 / .208 | .306 | −.034 | — |

All replayed models were complete: no failures, no non-finite trajectories, no non-positive gaps and no still-falling flags. The full table, with every CI and a labelled complete-case sensitivity, is in `comparison_table.csv` and `comparison_table.md`.

### Paired event bootstrap (ensemble − comparator, pooled Spearman difference)

| Comparator | ΔSpearman [95% CI] | ΔMAE |
|---|---|---|
| Baseline 1 | +.240 [.131, .346] | CI < 0 |
| Baseline 2 | +.408 [.256, .558] | CI < 0 |
| Subhi stored IDM | +.155 [.061, .271] | CI < 0 |
| Subhi stored IDM-AR(1) | +.755 [.606, .904] | CI < 0 |
| Canonical IDM replay | +.081 [.014, .169] | CI < 0 |
| **Unconstrained cf-stability MLP** | **BLOCKED (B1)** | — |

`paired_bootstrap.json` also has per-seed and per-controller results. The bootstrap requires the full key set and fails loudly on any missing or non-finite prediction.

## 3. Inconsistencies: resolved or documented (details in `inconsistencies.md`)

1. **Labelling.** Subhi's `Results/models/baseline5_cf_stability_mlp/` contains independent per-controller **monotone** MLPs, not the cf-stability MLP that `Configs/baselines.toml` describes. Their canonical label is now `subhi_monotone_independent_rollout` (see `model_identity_manifest.json`). The original files are untouched, and they must never be cited as baseline 5.
2. **Stale status text.** Both HANDOFF files still say "Nothing has been trained", which is inherited text. The artifacts take precedence.
3. **AR(1) σ.** Subhi's σ is the innovation SD; Siddharth's is the stationary SD. Subhi's values as stationary SDs are human .673, ACC-min .839, ACC-max .421. Feeding his σ into the canonical replay without conversion removes about 92% of the noise variance.
4. **IDM simulator.** The update equations match the canonical replay (difference 4e-13). However, Subhi's stored D̂ measures the dip from the **recorded** follower start level instead of the simulated one, which moves D̂ by up to .116. That explains his .697 against the canonical .771. Two further points:
   - His calibration loop updates the gap with `dt·v_lead[i+1]`, while the replay uses the leader displacement. This gives a speed difference of up to .156 m/s.
   - His `still_falling` flag uses a different test from the canonical one.
   The canonical numbers in this report are the ones that are comparable.
5. **Training-protocol differences** between the two monotone models:
   - Subhi trains with acceleration MSE + 0.5×(speed+gap) rollout loss, over 80 hard-coded transitions with 30 unscored.
   - He uses 300 steps per epoch (Siddharth: 73), per-type normalisation, U(0,1/n) initialisation, and selection on the combined validation loss.
   - Selected epochs: human 43–68, **ACC-min 74–95 (near the 100-epoch cap)**, ACC-max 18–22.
6. **Environment.** torch is blocked on this machine, and so are scipy.signal, scipy.integrate and scipy.stats. A numpy shim covers savgol, cumulative_trapezoid and rankdata. It was validated indirectly: the frozen counts matched exactly and the stored validation losses were reproduced to 1e-7. It was not compared against scipy directly.

## 4. Blockers

- **B1. Siddharth's checkpoints and predictions are not in either archive.** `Results/runs/` and `Results/runs_fixed_budget/` are git-ignored and stored on HPC at `~/phantom-jam-gns`. Without `Results/runs/baseline5_cf_stability_mlp/predictions.json`, there is no paired CI against the verified unconstrained baseline. To fix it, copy that file to `work/Inputs/cf_baseline_predictions.json` and rerun `run_all`; the comparison then runs automatically. Ideally also copy the 95 fixed-budget `predictions.json` files and the cf `best.pt` files, which the torch-free loader can read.
- **B2. No torch here.** Any training stage needs a different machine (HPC or Colab), or this machine's Application Control policy must allow torch.

## 5. What the evidence says

- **Independent weights plus rollout training do not close the gap.** Subhi's model has independent weights per controller (13,443 params total) and acc+rollout training. It scores pooled ≈.85, the same as Siddharth's shared-weight, acceleration-only monotone model (≈.84). The seed spread for both is about ±.01.
- **The whole pooled deficit is in ACC-min.** ACC-min has 60 of the 84 pairs. Every monotone variant sits at .71–.74 there; the unconstrained cf MLP reaches .83. For human pairs the cf MLP is also higher (.94 vs .87–.93). ACC-max has only 8 pairs from 2 events, so its numbers are not informative.
- **The factor that coincides with the gain is removing the sign constraint.** Its two companions are the cf trainer (unit rollout weight, global normalisation) and a different initialisation. This is unpaired and confounded, so it is a hypothesis, not a result.
- ACC-min checkpoints were selected late (epochs 74–95), so ACC-min may also be budget-limited.

## 6. Recommendation for the next experiment

1. **Unblock B1 first.** It costs no compute and gives the paired CI of monotone against unconstrained, which decides whether the ≈.03 pooled gap is real. The gap is ≈.10 on ACC-min, where it is more likely to survive.
2. **Stage 1a, a single-factor ablation on Subhi's verified pipeline.** Use exactly `src_main` `train.py` and `training_data.py`. Change only the `PositiveLinear` layers to ordinary `nn.Linear` (keeping the input sign flip is harmless), and train 5 seeds per controller. Evaluate with this Stage-0 harness (canonical replay plus strict paired bootstrap against the Subhi monotone checkpoints with the same seeds).
   - Add one budget control: the monotone model at max_epochs=200, patience 20, ACC-min only. This tests whether the late ACC-min selection is hiding a budget effect.
   - That is 15 + 5 = **20 network fits**, all small MLPs, a few GPU-hours at most.
   - If the unconstrained variant reaches ACC-min ≳.80, the monotone restriction is the bottleneck. The next step is then soft-sign penalties or the expressive monotone construction (Branch B), before any memory or lag model.
   - If it does not, the difference lies in the cf trainer's details. Port those one at a time: rollout weight 1.0, global normalisation, initialisation.
3. Put temporal models (the acceleration lag, a history MLP, a matched GRU) after this. They are only justified if a memoryless unconstrained model still leaves an ACC-min gap.
4. Keep using the canonical replay for every IDM and AR(1) comparison, with stationary σ, and never Subhi's stored D̂ values.

## 7. Reproduce

```
cd DL\work; $env:PYTHONPATH="Src"
..\.venv\Scripts\python.exe -m phantomjam.stage0.run_all --rebuild-data
..\.venv\Scripts\python.exe -m pytest Tests/test_stage0_*.py -q
```
Provenance (SHA-256 of inputs, code and outputs; package versions; commands) is in `provenance_manifest.json`.
