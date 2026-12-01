# Numerical checks C1–C9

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
| c9_dip_rule.py | Which follower dip rule measures D best? Candidates R0 (v3, reference), R1 (rise held 5 s), R2 (lowest speed over the capped search), R3 (lowest speed until back within 1 m/s), applied through the event code on simulated 5-car platoons (IDM with response lag; ACC-like and human-like; AR(1) noise, pre-event oscillation, 2 cm/s to 0.3 m/s speed noise; recovering and held leader slowdowns) (amendment 3, A9; 24 Nov 2026, synthetic) | 95th-percentile error of D, worst of ACC-like and human-like: R2 0.442, R1 0.855, R3 2.538 (R0 1.327): **R2 chosen**. Result table: `Results/events_v4/c9_dip_rule.md`. Side finding (leader only, all rules alike): at 0.17 to 0.29 m/s speed noise, held slowdowns fail the A1 hold test (noise exceeds the 1 m/s tolerance), so about 10% of runs give no event |

Conventions: dt = 0.1 s, Delta v = v_leader - v, m = 0.5 fv^2 - fdv fv - fs.
