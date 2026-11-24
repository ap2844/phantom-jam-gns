# Numerical checks C1–C8

Simulations of known linear car-following systems, used only to reason about estimators
and training choices. They are not project data. Run from this folder with `python3 <file>` (numpy, scipy); c2_sens.py loads c2_noise_injection.py from the same folder.
Results are recorded in the project doc `claude/phantom-jam-design-checks.md`.

| File | Question | Headline result |
| --- | --- | --- |
| c1_measurement_noise.py | How does GPS speed noise bias naive sigma and rho of AR(1) acceleration noise? Does a Kalman likelihood fix it? | Naive rho -0.47 to 0.63 vs true 0.95; Kalman with known obs. noise recovers rho 0.95 (1 min runs: 0.91-0.98) |
| c2_noise_injection.py | Does GNS-style training noise move a learned linear margin up or down? | With target correction, U (m = -0.110) reads +0.43 at eta = 0.1 m/s; without correction it stays negative |
| c2_sens.py | Same, for leader time scales 5, 20, 60 s | Flip at eta about 0.04-0.10 m/s (3-7% of speed SD) |
| c3_identifiability.py | Can drift and AR(1) noise be separated on short runs? | Yes when well specified (60 s x 5 followers); MSE-only fit biases m from -0.110 to -0.070 |
| c4_delay_misspec.py | What does a memoryless drift learn from a follower with a response delay? | rho pushed to 0.985-0.995, f_dv < 0, peak gain overstated |
| c2_scaling.py | Does the C2 flip point scale with the speed spread? (11 Nov 2026) | eta*/speed SD = 4.5-5.1% across an 8-fold change in spread; 3.2-6.5% across leader time scales 60-5 s |
| c5_label_check.py | Does the SD-ratio label R separate stable from unstable on a 5-car platoon? (11 Nov 2026) | No: stable S gets R = 1.16 when the leader does not recover; depth ratio D = 1.00. U shrinks a 12 s dip (D 0.98), grows a 20 s one (1.07) |
| c6_prereg_numbers.py | What do the prereg's noise and sample-size choices imply? (23 Nov 2026) | 0.02 m/s speed noise, 2 m/s dip: D spans 0.984-1.016 when true D is 1; 10 growing + 10 dying: AUROC 0.75 has 95% interval 0.53-0.97 |
| c7_search_margin.py | How long must the dip search window run past the leader's recovery? (24 Nov 2026, synthetic) | 5-car chain, delays up to 3 s per car: a 10 s margin gives a D error of 0.102 at the last pair, 20 s gives 0.000 |
| c8_dip_floor.py | Smallest direct-leader dip whose D noise band stays within 1 ± 0.05 (c6 method; amendment 2, A6; 24 Nov 2026, synthetic) | 2 cm/s noise: 0.5 m/s gives 0.946-1.058 (outside), 0.75 m/s 0.962-1.040 (inside): floor 0.75 m/s. At 5 cm/s only 1.5 and 2.0 m/s stay inside |

Conventions: dt = 0.1 s, Delta v = v_leader - v, m = 0.5 fv^2 - fdv fv - fs.
