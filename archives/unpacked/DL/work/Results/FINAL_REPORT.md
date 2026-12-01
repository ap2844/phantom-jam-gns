# Final report — learned car-following laws for disturbance amplification on AstaZero

Date: 2026-12-01. Scope: OpenACC **AstaZero only** (training, selection, validation, confirmation).
Detailed per-stage evidence: `Results/stage0..10/*REPORT*.md`, `summary.md`, `OVERNIGHT_SUMMARY.md`; running log:
`../PROJECT_CONTEXT.md`, `../HANDOFF_STAGE0.md`, `../HANDOFF_STAGE1.md`.

## 1. Headline

**V-ft** (an unconstrained per-controller MLP trained with acceleration + closed-loop rollout loss, then fine-tuned
per follower vehicle) is the best model found. Against the reproduced SOTA, the cf-stability MLP
(Gorodnichev & Moseva 2026), on the frozen test set (84 pairs, 21 events):

| model | test Spearman (ens) | test MAE | collisions (test) | gap RMSE |
|---|---|---|---|---|
| cf-stability MLP (SOTA, verified per-pair predictions) | .879 | .048 | 16 | 10.7 m |
| U-roll (same model class as SOTA, our reproduction) | .893 | .040 | — | — |
| **V-ft** | **.929** | **.027** | **1** | **2.8 m** |

Paired event bootstrap (1000 resamples, vehicle × setting strata, strict key checks), V-ft − cf:
**Spearman +.050 [.022, .072], MAE −.022 [−.029, −.015]**. Per seed: +.049, +.022, +.053, +.044, +.034.

Caveat that must accompany the claim: the test set had been seen in earlier project phases, so these are a
*development-informed historical comparison*, not a blind confirmation. All model choices were made on dev
(train+val, 150 pairs) or leave-one-run-out CV-dev with pre-declared rules; test was reported, never used to decide.

## 2. Task and evaluation (unchanged, frozen)

- Learn a = f(s, Δv, v; controller), Δv = v_leader − v, Δt = 0.1 s, semi-implicit Euler, speed floor 0.
- Replay each follower behind its recorded leader; predict D = follower dip / leader dip (rule R2, events_v4,
  prereg amendment 3). Primary metric: pooled Spearman(D̂, D); secondary: MAE; feasibility: non-finite / non-positive gap.
- Frozen data: 539,147 pair rows; 59 events / 234 valid D; test 21 events / 84 pairs (ACC-min 60, human 16, ACC-max 8).

## 3. Why V-ft wins — the evidence chain

1. **The sign (monotone) constraint was the bottleneck** (Stage 1a). Subhi's checkpoints labelled "cf-stability" are
   actually monotone independent MLPs (test .843–.859); dropping the constraint costs nothing in feasibility once a
   rollout loss is used and gains ~.08 on ACC-min.
2. **The rollout loss is essential** for closed-loop feasibility (Stage 1a).
3. **Temporal context does not help** (Stage 2: lag, history L=10/30, longer horizons — none advance; teacher-forced lag
   is a shortcut that hurts). A transformer (T-attn30, Stage 9) ties on dev (+.002 [−.023, .025]) and collapses on test
   (.520; human nets unstable in closed loop). Recurrent comparators cf-GRU64 / cf-LSTM64 collapse on test (ens −.06 / .82).
4. **Controller identity at vehicle level is the signal** (Stage 6). The four commercial ACC firmwares (Audi A6, BMW X5,
   Mercedes A-Class, Tesla Model 3) differ (e.g. test ACC-min mean D Audi 1.105 vs BMW 1.254). Removing the vehicle token
   from the transformer costs −.088 dev.
5. **It is not extra training** (Stage 7). U-ft / U-ft-x4 receive the same additional gradient steps without the vehicle
   split and equal U-roll. V-ft − U-ft: CV-dev **+.102 [.053, .169]**, test +.036 [.013, .060].
6. **It is not an implementation artefact.** Three independent implementations agree:
   numpy hand-written backprop (dev ens .953), local GPU PyTorch batched ensemble (.954; vs cf +.039 [.006, .060]),
   HPC PyTorch (.951). All seed means fall inside the numpy seed range.
7. **It is not at the measurement ceiling.** Test-retest of D under OXTS-like speed noise gives a ceiling ≈ .995; dip-rule
   sensitivity gives ≈ .995 on test, .962 on dev. Remaining error is model error.

## 4. Generalisation (leave-one-run-out CV-dev)

| model | CV-dev all | human | ACC-min | ACC-max | MAE |
|---|---|---|---|---|---|
| U-roll | .735 | .758 | .782 | .042 | .063 |
| **V-ft** | **.834** | .515 | **.894** | .105 | **.046** |

V-ft's gain is driven by ACC-min (the bulk of the data, 5 run-level folds). Human and ACC-max CV use blocked
leave-one-event-out within a single run and are weak/fragile. Human CV is a known weakness of V-ft; a pre-declared
hybrid (V-ft for ACC + U-roll for human, `scripts_hybrid_h1.py`) restores human CV (.758) but ties pooled
(CV +.001 [−.003, .007]; collisions 3 vs 2) and does not replace V-ft.

## 5. Hypotheses tested and rejected (pre-declared rule: dev ens ≥ V-ft + .01, CI lo > −.01, CV ACC-min ≥ 0, MAE, collisions)

| hypothesis | result | verdict |
|---|---|---|
| Amplification-aware loss λ_D (Stage 4) | CV ACC-min +.004, collisions 2→11 | no |
| Vehicle embedding V-emb / from-scratch V-roll | .921 test, 6 collisions / overfits (.766) | no |
| Shrink to parent λ ∈ {0.1, 1, 10} | dev −.036 … −.087 | no |
| Bounded (scaled tanh) output | dev −.003, CV −.051, 30 collisions | no |
| Leader / pair conditioning | dev −.089 / −.097 | no |
| Softplus / SiLU activations | dev −.045 / −.020; softplus parent 19 collisions | no |
| AR(1) Gaussian-likelihood training | dev −.009 [−.019, −.001], 0 collisions | no (closest) |
| V-ft + V-emb ensemble | dev +.000, 12 collisions | no |
| Per-vehicle isotonic calibration | CV-dev ρ .834 → .770 | no |
| Transformer T-attn30 | dev +.002, test .520 | no |
| cf-GRU64 / cf-LSTM64 / cf-MLP-jac | test −.06 / .82 / .863 | below V-ft |

## 6. Findings on stability, noise and the GNS correction

- **The GNS target correction causes false "stable" classifications.** Noise audit (U-roll architecture, η = 5 % SD(v),
  100 fixed epochs, 5 seeds): the corrected arm (target a − δ/Δt) yields stable-margin share .58 (selected checkpoint)
  vs .02 clean, test ρ .46; the sham correction (independent δ′) and plain noise do not. The partial correction (α = .5)
  sits between. The predicted "healthy" derivative shift (f_s ↑, f_v ↓ only) was **falsified**: corrected arms distort
  f_Δv strongly (2.41 vs .20 clean).
- **Stochastic replay does not help ranking.** AR(1) replay (stationary σ, ρ from residuals, 100 draws): per-draw ρ below
  deterministic (dev ens .907 vs .953), mean D̂ biased upward (+.004).
- **Linear margin vs closed-loop D disagree.** Almost all equilibria of all models read string-unstable (human
  .97–.98); R4 (ACC-min less stable than ACC-max) holds for V-ft in 4/5 seeds, R5 (human less stable than ACC) in 1/5.
  The local margin is not a reliable proxy for the measured amplification ratio.
- **AR(1) σ convention mismatch** between the two source repos (Subhi: innovation SD; Siddharth: stationary
  SD = σ_innov / √(1 − ρ²)), and Subhi's stored IDM D̂ used the recorded start level (.697 vs canonical .771) — Stage 0.

## 7. Limitations

- Test set not blind (see §1). A blind confirmation would need new AstaZero events, which do not exist under the frozen
  extraction; leave-one-run-out CV is the robustness substitute.
- Small subgroups: ACC-max 8 test pairs, human 16; their per-controller numbers have wide intervals.
- Only 3 distinct platoon orders: follower vehicle and platoon position are partly confounded (not separately testable).
- PyTorch versions of the cf-GRU/LSTM comparators were not run (CPU versions were).
- The numpy engine replaced torch locally because Windows App Control blocks torch/scipy DLLs; equivalence was verified
  against two torch implementations.

## 8. Reproduction

From `DL/work` with `$env:PYTHONPATH="Src"` and `..\.venv\Scripts\python.exe`:
Stage 1 `phantomjam.stage1.sweep/evaluate` (Configs/stage1), Stage 6 `phantomjam.stage6` (Configs/stage6/candidates.toml),
controls `phantomjam.stage7`, overnight `phantomjam.stage10.queue --workers 14` then `phantomjam.stage10.summarize`.
Detached launchers: `../scripts/run_stage*.ps1`, `run_overnight.ps1`. GPU (WSL): `Src/phantomjam/stage9/*.sh`.
HPC (key auth, `~/dl_stage8`): `phantomjam.stage8`. Pristine source repos (`src_sidold/`, `src_main/`) are untouched;
tree hashes in `../pristine_tree_hashes_before.txt`.

## 9. Recommendation

Report V-ft as the best AstaZero model with the paired comparison against the verified cf-stability MLP, the U-ft
control, the three-implementation agreement and the CV table, together with the non-blind-test caveat and the weak
human / ACC-max CV. Report the GNS-correction false-stability finding as a separate, robust negative result.
