# STAGE 11 PLAN — same-information benchmark tracks (pre-declared 2026-12-01, before any run)

Scope: AstaZero only. Frozen events_v4, frozen splits, canonical numpy replay + scoring (stage0/stage10 evalcore).
Test reported, never used to decide. 5 seeds, paired event bootstrap (1000, strict keys).

## Models
Track A (controller-type info only): cf-stability (verified supplied predictions; full-data only), cf-MLP-jac (our reimpl,
stage5), U-roll (stage1), **IDM-type** (IDM fitted per controller type on train, closed-loop rollout loss or acc-MSE fit,
bounded params; deterministic replay).
Track B (vehicle-aware): V-ft (stage6), **cf-V-ft** (cf-MLP-jac parent fine-tuned per (type x follower vehicle) with the
EXACT V-ft protocol: <=30 epochs, patience 5, lr 3e-4, parent epoch 0 candidate, same slot seeds, cf penalty kept),
**IDM-veh** (IDM fitted per (type x vehicle), same fitter as IDM-type).
All new models: full-data fits + leave-one-run-out CV-dev (stage4 folds) where trainable.

## Metrics
Pooled + per-controller Spearman, MAE, collisions, non-finite; gap RMSE and speed RMSE (standard CF trajectory metrics);
E2 within-(type x vehicle) Spearman.

## Pre-declared decision rules
- Track B claim "V-ft SOTA (vehicle-aware)" iff V-ft − cf-V-ft AND V-ft − IDM-veh both have CV-dev pooled diff CI lo > 0
  and dev-ens diff >= 0. If V-ft − cf-V-ft CI contains 0 (either split) -> conclusion "vehicle conditioning is what
  matters" (tie).
- Track A: report U-roll − cf (test, CI) and U-roll − IDM-type; no SOTA claim unless CI lo > 0 on CV-dev and test.
- Vehicle-conditioning effect: cf-V-ft − cf-MLP-jac and IDM-veh − IDM-type reported (CV-dev, test).
