"""S6 documents: model identity manifest, training-protocol table and inconsistencies.md.

Every number is read from computed results (passed in `ctx`) or quoted from a named source file.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from phantomjam.learn_data import learning_splits
from phantomjam.stage0.common import CKPT_DIR, OUT, SUB, TYPES, SID, write_json


def split_comparison(pairs: pd.DataFrame, datasets: dict) -> dict:
    """Siddharth's learning_splits (learn_data.py) vs Subhi's split, per controller type (row counts)."""
    ls = learning_splits(pairs)
    out = {}
    for t in TYPES:
        s = ls[ls.controller_type == t].split.value_counts().to_dict()
        d = datasets[t]
        out[t] = {"siddharth_train": int(s.get("train", 0)), "siddharth_val": int(s.get("val", 0)),
                  "siddharth_test": int(s.get("test", 0)), "siddharth_excluded": int(s.get("excluded", 0)),
                  "subhi_train": int(len(d.train)), "subhi_validation": int(len(d.validation)),
                  "subhi_test": int(len(d.test)), "subhi_buffer_dropped": int(len(d.buffer)),
                  "subhi_excluded": int(len(d.excluded)),
                  "train_equal": bool(s.get("train", 0) == len(d.train)),
                  "test_equal": bool(s.get("test", 0) == len(d.test))}
    return out


def protocol_table(ck_rows: list, splits: dict) -> list[dict]:
    hist = {}
    for r in ck_rows:
        hist.setdefault(r["controller_type"], []).append((r["seed"], r["history_len"], r["best_epoch"]))
    n_train_sid = sum(v["siddharth_train"] for v in splits.values())
    sid_steps = math.ceil(n_train_sid / 4096)
    fmt = lambda t: "; ".join(f"s{s}: {n} ep (best {b})" for s, n, b in sorted(hist[t]))
    return [
        {"aspect": "architecture", "subhi": "3 independent MonotoneAccelerationMLPs (3-64-64-1, tanh), 4,481 params each, 13,443 per system",
         "siddharth": "1 shared-weight MonotonicDrift: shared positive matrices, controller-specific biases, 4,739 params (models.py, Docs/model_spec.md)"},
        {"aspect": "positive-weight init", "subhi": "effective weights ~ U(0, 1/n_in) then inverse softplus (monotone_mlp.py)",
         "siddharth": "effective weights ~ U(0.5/n_in, 1.5/n_in) (models.py: row sums near 1)"},
        {"aspect": "input normalisation", "subhi": "per controller type, mean/std of that type's gradient-training rows (np std, float32 stored)",
         "siddharth": "one global mean/scale over all training rows (training.py: scale=max(std,1e-5))"},
        {"aspect": "training objective", "subhi": "acc_weight*MSE(acc, 4096 random rows) + rollout_weight*rollout loss; weights 1.0/1.0 (Configs/baselines.toml); rollout loss itself is 0.5*(speed+gap normalised MSE)",
         "siddharth": "primary: acceleration MSE only (rollout training optional, off for the primary seeds per model_spec.md)"},
        {"aspect": "rollout length", "subhi": "HARD-CODED 81 samples / 80 transitions (30 warm-up + 50 scored) in train.py; config key rollout_horizon_steps=50 is read but unused",
         "siddharth": "n/a for primary; optional rollout training uses 50 steps, 256 segments"},
        {"aspect": "steps per epoch", "subhi": "300 (fixed, Configs/baselines.toml steps_per_epoch)",
         "siddharth": f"min(ceil(N_train/4096), cap): N_train(all types, rebuilt) = {n_train_sid} -> {sid_steps}"},
        {"aspect": "batch / optimiser", "subhi": "Adam lr 1e-3, weight_decay 0.0, batch 4096 (+256 rollout segments), grad clip 10",
         "siddharth": "Adam lr 1e-3, weight_decay 0, batch 4096, grad clip 10"},
        {"aspect": "epochs / early stopping", "subhi": "max 100, patience 10 on combined validation loss; actual epochs per history: "
                    + " | ".join(f"{t}: {fmt(t)}" for t in TYPES),
         "siddharth": "audit arms: 100 actual epochs, patience disabled; best-validation and final-epoch checkpoints kept"},
        {"aspect": "validation / selection", "subhi": "acc MSE over all validation rows + rollout loss on <=256 fixed segments (combined val_total); ACC-max validation = 2,400 rows / 16 segments",
         "siddharth": "clean acceleration MSE on the registered validation set"},
        {"aspect": "validation sets", "subhi": "ACC-min: platoon8 (val split); human: last 15% of platoon3 train; ACC-max: last 15% of platoon4 train; 60 s buffer",
         "siddharth": "same time-block rule (learn_data.learning_splits); see row counts below"},
        {"aspect": "row counts (train/val/test)", "subhi": {t: [splits[t]["subhi_train"], splits[t]["subhi_validation"], splits[t]["subhi_test"]] for t in TYPES},
         "siddharth": {t: [splits[t]["siddharth_train"], splits[t]["siddharth_val"], splits[t]["siddharth_test"]] for t in TYPES}},
        {"aspect": "seeds", "subhi": "0-4 per controller (seed k = {human_k, ACC-min_k, ACC-max_k}); torch.manual_seed + numpy default_rng(seed)",
         "siddharth": "0-4 (torch.manual_seed + numpy)"},
        {"aspect": "checkpoint contents", "subhi": "model_state_dict (incl. input_mean/std buffers), input_mean/std, controller_type, seed, best_validation_loss, history",
         "siddharth": "not in the archive (HPC only)"},
    ]


def identity_manifest(ck: dict, protocol: list, ckpt_hashes: dict) -> dict:
    s = ck["summary"]
    return {
        "directory_label_in_repo": "src_main/phantom-jam-gns-main/Results/models/baseline5_cf_stability_mlp/",
        "label_per_Configs/baselines.toml": "baseline5_cf_stability_mlp = unconstrained cf-stability MLP, tanh 3-64-64-1, standardised (gap, speed, dv)",
        "actual_identity": "Subhi independent per-controller MONOTONE MLP + rollout (3 networks per seed, softplus-positive weights, "
                           "sign-flipped speed input, trained with acc-MSE + rollout loss)",
        "evidence": {
            "state_dict_keys": ["input_mean", "input_std", "layer1.raw_weight", "layer1.bias", "layer2.raw_weight",
                                "layer2.bias", "output_layer.raw_weight", "output_layer.bias"],
            "raw_weight_keys_present_in_all_15": s["all_have_raw_weight_keys"],
            "n_params_each_is_4481": s["all_param_counts_4481"],
            "derivative_signs_f_s>=0_f_dv>=0_f_v<=0_numerically_verified_all_15": s["all_signs_ok"],
            "source_code": ["src_main Src/phantomjam/monotone_mlp.py (PositiveLinear: softplus(raw_weight))",
                            "src_main Src/phantomjam/train.py (output dir Results/models/baseline5_cf_stability_mlp, acc+rollout loss)"],
            "val_loss_recomputed_max_rel_error": s["max_val_total_rel_error"],
        },
        "is_this_the_verified_unconstrained_cf_baseline": False,
        "the_unconstrained_cf_baseline_lives_at": "HPC ~/phantom-jam-gns/Results/runs/baseline5_cf_stability_mlp/ (not in archives)",
        "recommended_label": "subhi_monotone_independent_rollout",
        "checkpoints": ckpt_hashes,
        "training_protocol_differences": protocol,
    }


def write_inconsistencies(ctx: dict) -> None:
    ck, idm, tab = ctx["checkpoint_audit"]["summary"], ctx["idm_check"], ctx["table"]
    s1 = ctx["s1"]
    L = ["# Inconsistencies, findings and caveats (Stage 0 / 0B)", "",
         "Everything below is computed or quoted from the named file; nothing is inferred without saying so.", ""]
    # ---- 1
    L += ["## 1. Labelling: Subhi's `baseline5_cf_stability_mlp` is not the cf-stability baseline", "",
          "- The directory `Results/models/baseline5_cf_stability_mlp/` and `Configs/baselines.toml` call it the unconstrained "
          "cf-stability MLP. The 15 checkpoints are independent per-controller **monotone** MLPs: "
          f"`raw_weight` keys in all 15 ({ck['all_have_raw_weight_keys']}), 4,481 parameters each ({ck['all_param_counts_4481']}), "
          f"derivative signs f_s>=0, f_dv>=0, f_v<=0 verified numerically on a supported-state grid for all 15 ({ck['all_signs_ok']}), "
          "trained with acceleration MSE + rollout loss (`train.py`).",
          "- Recommended label: `subhi_monotone_independent_rollout`. The verified unconstrained cf baseline is Siddharth's "
          "`Results/runs/baseline5_cf_stability_mlp/predictions.json` on HPC (not in either archive): the paired comparison against it is BLOCKED "
          "(see `paired_bootstrap.json`).",
          "- Both HANDOFF.md files (identical, inherited from the original handoff) still say 'Nothing has been trained'; `src_main` contains 15 trained checkpoints.", ""]
    # ---- 2
    L += ["## 2. AR(1) sigma convention differs between the repositories", "",
          "| controller | rho | Subhi `sigma` (stored) | meaning in his code | stationary SD = sigma/sqrt(1-rho^2) | if fed to canonical replay (stationary convention) as-is, effective innovation SD |",
          "| --- | --- | --- | --- | --- | --- |"]
    for r in idm["ar1_conventions"]:
        L.append(f"| {r['controller_type']} | {r['rho']:.5f} | {r['subhi_sigma_stored']:.5f} | innovation | "
                 f"{r['subhi_stationary_sd']:.4f} | {r['if_subhi_sigma_fed_to_canonical_replay_as_stationary_effective_innovation']:.5f} "
                 f"(x{r['noise_underestimate_factor_if_misread']:.3f}) |")
    L += ["",
          "- Subhi (`idm_ar1.py`): Kalman `Q = diag(0, sigma^2)`, replay `xi <- rho*xi + N(0, sigma)`, initial `xi ~ N(0, sigma/sqrt(1-rho^2))`: "
          "`sigma` is the **innovation** SD. Siddharth (`baseline4.py`, `replay.py`, `Docs/model_spec.md`): `sigma` is the **stationary** SD, "
          "innovation = `sigma*sqrt(1-rho^2)`.",
          "- Other fit differences: Subhi bounds rho in [0.80, 0.99999] and innovation sigma in [0.03, 0.30] (ACC-max fitted innovation 0.0338 is "
          "0.0038 above the lower bound, not flagged at bound by his 1e-4 test); Siddharth bounds rho in [0, 0.9999] and log stationary sigma in [-8, 3]. "
          "Initial Kalman covariance differs (Subhi P_vv=1.0 on the first observation; Siddharth P_vv=0.02^2).",
          f"- Validation of my port of `idm_ar1_replay.py` against his stored per-seed D_hat: max abs difference "
          f"{idm['ar1_port_validation_vs_stored_per_seed']['max_abs_diff_per_seed_matrix']:.2e} over 84 pairs x 20 seeds (his replay is internally consistent with his convention).",
          "- Pooled test Spearman / MAE vs D of the IDM+AR(1) variants (20-seed means): "
          + "; ".join(f"{k}: {v['spearman_vs_D']:.3f} / {v['mae_vs_D']:.3f}" for k, v in idm["ar1_variant_scores_test_pooled"].items())
          + ". Feeding Subhi's innovation sigma into the canonical (stationary) replay silently removes ~92% of the noise and gives ~the deterministic IDM score.", ""]
    # ---- 3
    st = idm["idm_variant_scores_test_pooled"]
    cm = idm["idm_variant_comparisons"]
    L += ["## 3. IDM simulator: Subhi's replay differs from the canonical replay", "",
          "Subhi's fitted IDM parameters (`idm_parameters.json`) were replayed through (a) a port of his `idm_replay.py` (float64), validated against his stored "
          f"`baseline3_dhat_amendment3_test.csv` (max abs diff {cm['port_vs_stored (should be ~0: validates the port)']['max_abs_diff']:.1e}), and (b) the canonical numpy replay. "
          "Pooled test Spearman / MAE vs D:", "",
          "| variant | Spearman | MAE |", "| --- | --- | --- |"]
    for k, v in st.items():
        L.append(f"| {k} | {v['spearman_vs_D']:.4f} | {v['mae_vs_D']:.4f} |")
    L += ["", "Attribution (per-pair absolute D_hat differences, 84 test pairs):", "",
          "| comparison | max | mean |", "| --- | --- | --- |"]
    for k, v in cm.items():
        L.append(f"| {k} | {v['max_abs_diff']:.3e} | {v['mean_abs_diff']:.3e} |")
    L += ["",
          "- **Dominant cause:** Subhi's `replay_event_pair` computes `D_hat = (foll_start_recorded - min_simulated)/lead_depth`, i.e. it uses the "
          "*recorded* follower start level, whereas the registered/canonical rule applies R2 to the *simulated* series (start level = mean of the simulated speed over "
          "[window_start, t_fall)). With the simulated start level his port equals the canonical replay to ~1e-13 (float64), so the update equations "
          "(speed first, gap by recorded leader displacement) are mathematically identical to the canonical ones.",
          f"- Float32 (canonical) vs float64: max {cm['attribution_precision (canonical f64 vs canonical f32)']['max_abs_diff']:.1e} in D_hat.",
          "- His `still_falling_at_boundary` flag is a negative linear trend over the last <=5 s (" + ctx["subhi_flags"] + "); "
          "the canonical flag is the strict 'end below every earlier sample' test of R2 (" + ctx["canon_flags"] + "). The flags are not comparable.",
          "- **Calibration vs replay gap update:** `idm.py` (calibration rollout) advances the gap with `dt*(v_lead[i+1] - v_new)`; the replay advances it with the "
          "recorded leader displacement `x_lead[i+1]-x_lead[i]` (the pair table's `x_lead` is the trapezoid integral of `v_lead`). These differ by `dt*(v_lead[i+1]-v_lead[i])/2` per step. "
          f"On the test windows the two updates give simulated speeds up to {idm['gap_update_divergence_on_test_windows']['max_abs_speed_diff_mps']:.3f} m/s and gaps up to "
          f"{idm['gap_update_divergence_on_test_windows']['max_abs_gap_diff_m']:.2f} m apart; the pooled D_hat Spearman moves from "
          f"{st['port_subhi_idm_replay_float64_recorded_start']['spearman_vs_D']:.3f} to {st['port_subhi_with_calibration_gap_update']['spearman_vs_D']:.3f}. "
          "The stored `speed_rmse` of each fit is reproduced with the calibration update:", "",
          "| controller | stored RMSE | recomputed (calibration update) | recomputed (replay update) | params at bound |", "| --- | --- | --- | --- | --- |"]
    for t, c in idm["calibration_objective_check"].items():
        atb = ", ".join(k for k, v in c["parameters_at_bound"].items() if v) or "none"
        L.append(f"| {t} | {c['stored_speed_rmse']:.6f} | {c['recomputed_calibration_update']:.6f} | {c['recomputed_replay_displacement_update']:.6f} | {atb} |")
    L += ["",
          "- Several fitted IDM parameters sit on their bounds (table).", "",
          "Per-type Spearman vs D (test): " + ctx["idm_type_cmp"] + ". "
          "Replayed canonically, Subhi's IDM parameters reproduce Siddharth's stored baseline-3 per-type ranking closely (the stored Siddharth "
          "values come from his own fit, whose parameters are not in the archive, so identical parameters are NOT verified); Subhi's *stored* baseline-3 numbers differ "
          "from both because of the recorded-start-level deviation above. His baseline-3 ranking is therefore not directly comparable with Siddharth's "
          "or with the canonical replay of the monotone checkpoints.", ""]
    # ---- 4
    L += ["## 4. Training-protocol differences (see `model_identity_manifest.json` for the full table)", "",
          "| aspect | Subhi | Siddharth |", "| --- | --- | --- |"]
    for r in ctx["protocol"]:
        a, b = r["subhi"], r["siddharth"]
        L.append(f"| {r['aspect']} | {a} | {b} |")
    L += [""]
    # ---- 5
    L += ["## 5. Reproduction notes and environment", "",
          "- PyTorch **and** the scipy `cython_blas` extension are blocked by the Windows Application Control policy, so `scipy.signal`, `scipy.integrate`, `scipy.stats` "
          "cannot be imported. `phantomjam/stage0/scipy_shim.py` provides numpy ports (savgol_filter mode='interp', cumulative_trapezoid, rankdata) that are installed "
          "automatically; the frozen modules are unmodified. The rebuilt pair table matches STATE.md (539,147 rows / 867 chunks) and every frozen event count; "
          "the shim's savgol/rankdata equivalence to scipy is verified by polynomial-reproduction and tie-handling tests but could NOT be checked against scipy itself.",
          "- The frozen modules write into committed `Results/` paths. On Windows they write CRLF line endings, so every regenerated file is byte-different from "
          "the committed LF file: " + (", ".join(f"`{e['path']}` (identical after line-ending normalisation: {e['identical_after_line_ending_normalisation']})"
                                         for e in s1.get("rebuild", {}).get("changed_by_frozen_modules", [])) or "(rebuild not run in this invocation; see `s1_data_verification.json`)")
          + ". `Results/events_v4/summary.md` (all-campaign overview) differs in content because the other campaigns' parquets do not exist here. "
          "All were restored byte-for-byte from `src_sidold`; the regenerated copies are in `Results/stage0/s1_regenerated/`.",
          "- Subhi's checkpoints were recomputed in float32 numpy; best_validation_loss agrees to "
          f"{ck['max_val_total_rel_error']:.1e} relative (max, {ck['max_val_total_rel_error_checkpoint']}). That residual is float32 summation-order noise "
          "(torch vs numpy BLAS) amplified by the 80-step rollout, not a data/split mismatch (input statistics are bit-identical).", ""]
    (OUT / "inconsistencies.md").write_text("\n".join(L), encoding="utf-8")

