# PROJECT CONTEXT — read this first (master handoff for any new agent/account)

Last updated: 2026-11-30 (Opus main session). Keep this file current; detailed logs live in the
stage HANDOFF files.

**FINAL REPORT: `work/Results/FINAL_REPORT.md` (2026-12-01) — read this first for results.**

## 0. SCOPE RULE (user): AstaZero ONLY — no other dataset for anything (train, pretrain, validate, confirm).

## 1. The research problem
Learn a car-following acceleration law a = f(s, Δv, v; controller) (s gap m, Δv = v_leader − v, v
follower speed, Δt = 0.1 s, semi-implicit Euler, speed floor 0) from OpenACC **AstaZero** (JRC),
then replay each follower behind its recorded direct leader and predict the per-event disturbance
amplification ratio **D** (follower dip depth / leader dip depth, rule R2 capped search, frozen
"events_v4", prereg amendment 3). Primary metric: **pooled Spearman(D̂, D)** on the frozen test set
(21 events, 84 pairs: ACC-min 60, human 16, ACC-max 8); secondary: MAE; plus feasibility (non-finite,
non-positive gap). Controllers: human, ACC-min, ACC-max (independent nets per controller).

**SOTA to beat on this benchmark**: cf-stability MLP (Gorodnichev & Moseva 2026, Mathematics 14(22) 4152),
reproduced by Siddharth: test Spearman .879, MAE .048 (stored aggregate; per-pair predictions on HPC only).

## 2. Directory map (`C:\Users\Anvay 4\Downloads\DL`)
| Path | What |
|---|---|
| `src_sidold/`, `src_main/` | pristine extracts of Siddharth's and Subhi's repos — NEVER modify (hashes in `pristine_tree_hashes_before.txt`) |
| `work/` | working copy (Siddharth repo + data + our new packages) |
| `work/Data/raw/astazero`, `work/Data/processed/astazero` | downloaded + rebuilt frozen data (pairs 539,147 rows; events_v4) |
| `work/Src/phantomjam/stage0..3/` | our torch-free code (loader, replay, scoring, numpy trainers, lag/history/GRU) |
| `work/Configs/stage1..3/` | experiment configs |
| `work/Results/stage0..3/` | outputs + reports |
| `scripts/run_stage*.ps1` | detached pipeline launchers (resumable) |
| `STAGE0_PLAN.md`, `STAGE1_PLAN.md` | plans incl. pre-declared decision rules |
| `HANDOFF_STAGE0.md`, `HANDOFF_STAGE1.md` | append-only status logs (Stage 1–3 all logged in HANDOFF_STAGE1) |

## 3. Environment gotchas
- Windows App Control blocks **torch** and **scipy compiled modules** → everything is numpy with
  hand-written backprop; `import phantomjam.stage0` installs a numpy scipy shim.
- Python: `DL\.venv\Scripts\python.exe` (system site pkgs + pyarrow, pytest); cwd `DL\work`,
  `$env:PYTHONPATH="Src"`. 16C/32T Ryzen 9950X: use 16 workers (SMT gives no gain).
- Long jobs: launch detached via `Start-Process powershell -File scripts\run_*.ps1`; each writes a
  `PIPELINE_DONE.txt` marker. Sweeps are resumable.

## 4. Results so far (all verified by the Opus reviewer)
- Stage 0/0B (`work/Results/stage0/STAGE0_REPORT.md`): Subhi's "baseline5_cf_stability_mlp" checkpoints are
  actually *monotone* independent MLPs (test ≈ .843–.859). Repos share frozen evaluation code (213 identical files).
  AR(1) σ conventions differ (Subhi innovation, Siddharth stationary); Subhi's stored IDM D̂ uses recorded start level.
- Stage 1a (`work/Results/stage1/STAGE1A_REPORT.md`): **sign (monotone) constraint is the bottleneck**
  (ACC-min −.08 paired, CI<0 every seed). **U-roll** (unconstrained independent MLP + acc + rollout loss)
  test ens .893 / .040 — matches/exceeds stored cf (.879/.048), but it is the same model class (reproduction).
  Rollout loss essential for feasibility.
- Stage 2 (running): lag (u-mode, teacher), history MLP (L=10, 30), rollout weight 2, horizon 150.
- Stage 3 (built, not run): GRU (slow in numpy, ~100 s/epoch under load), gap-barrier penalty.

## 5. Rules we follow
- Frozen prereg/extraction/splits/historical results are never edited; new outputs go in new dirs.
- Model choice on DEV (train+val events, 150 pairs) with pre-declared rules; test reported for all configs,
  labelled "development-informed historical comparison" (test was seen before).
- Paired event bootstrap with strict key checks; never drop failures.
- Agent workflow: Opus plans/reviews; one Sonnet subagent implements per task; Opus verifies independently.

## 5b. Long-term plan
`LONG_TERM_PLAN.md` (2026-11-30): SOTA claim definition, comparator panel (cf MLP/GRU/LSTM ± penalty,
IDM-AR1, KIDL-style), phases A–E. Phase C1 (differentiable amplification loss on train events) + D1
(leave-one-run-out CV dev) infrastructure dispatched to Sonnet as package `stage4`.

## 5c. Pipeline status (2026-11-30 ~23:10)
- Stage 2 done (no advance; report work/Results/stage2/STAGE2_REPORT.md).
- Stage 4 running (`scripts/run_stage4.ps1`): amplification loss λ_D ∈ {0.3,1,3} + LORO CV (U-roll vs U-roll-D1).
- Stage 5 QUEUED (`scripts/run_stage5.ps1` waits for stage4 marker): cf-GRU64, cf-LSTM64 (persistent-state,
  ~120–150 s/epoch → hours), cf-MLP-jac (cf penalty, partial reimpl.), U-roll-soft0.1/1.
- 2026-12-01: Stage 4 DONE → C1 amplification loss does NOT advance (CV ACC-min +.004, test +.005, collisions 2→11);
  report work/Results/stage4/STAGE4_REPORT.md. Stage 5 comparators now running.
- New lead: per-VEHICLE heterogeneity (4 different commercial ACC firmwares; test ACC-min mean D Audi 1.105 vs BMW 1.254).
  Stage 6 (vehicle-conditioned V-roll / V-emb / V-ft) infra dispatched to Sonnet.
- 2026-12-01 00:25: Stage 6 launched CONCURRENTLY with Stage 5 (`scripts/run_stage6.ps1`, 12 workers):
  sweep (135 fits) → evaluate → SWEEP_DONE.txt → CV (495 fits) → evaluate → PIPELINE_DONE.txt.
  Stage 5 RNN comparators are slow (0 of 75 done after 20 min; RNN fits first).
- 2026-12-01: **Stage 6 full-data result: V-ft (U-roll fine-tuned per follower vehicle) test ens .929/.027,
  paired vs U-roll +.036 [.013,.059], MAE −.013** (report work/Results/stage6/STAGE6_REPORT.md). Pending: Stage 6
  CV (running), U-ft extra-training control (Stage 7 infra dispatched), Stage 5 comparators (running).
- 2026-12-01 ~01:30: Stage 6 CV restricted to V-ft, V-emb (V-roll dropped; config edited, commented) and restarted
  via `scripts/run_stage6_cv.ps1` (275 CV fits, resumable). Stage 7 (U-ft, U-ft-x4 controls) QUEUED via
  `scripts/run_stage7.ps1` (waits for work/Results/stage6/PIPELINE_DONE.txt). Stage 5 still running.
  Known test notes: test_events_v3/v4 golden-hash failures are pre-existing (STATE.md); test_stage0_ptload passes alone
  (flaky under full-suite load).
- 2026-12-01: HPC access via SSH KEY ONLY (`ssh -i %USERPROFILE%\.ssh\id_ed25519_hpc siddharth.singh.ug24@10.1.45.201`;
  never use/read any password file). B1 RESOLVED: verified cf-MLP predictions copied → work/Inputs/.
  **V-ft ens vs verified cf-MLP (paired, test): +.050 [.022,.072] Spearman, −.022 [−.029,−.015] MAE; collisions 1 vs 16.**
  Stage 8 dispatched: independent PyTorch reimplementation of U-roll + V-ft trained on HPC (Slurm rtx, ≤2 jobs,
  dir ~/dl_stage8), weights evaluated locally with canonical numpy replay.
- 2026-12-01 ~03:00: transient memory-allocation failures (3 pipelines concurrently) → stage6 CV 172/258 failed,
  some stage5 fits failed. Partial CV (V-ft seed 0 only): CV-dev ACC-min .884 vs U-roll .782 (+.102 [.040,.199]).
  `scripts/run_repair.ps1` QUEUED: waits for stage5+stage7 markers, then sequentially re-runs (resumable) stage6 CV,
  stage5 sweep, stage7 sweep+CV and their evaluations → marker work/Results/REPAIR_DONE.txt.
  LESSON: never run > 2 pipelines (≈ 28 workers) concurrently on this machine.
- 2026-12-01: Stage 8 submitted on HPC: jobs 18669 (s8_A seeds 0-2), 18670 (s8_B seeds 3-4), rtx gpu:1g.24gb, PENDING
  (Resources/Priority). Code ~/dl_stage8 (data = OUR parquet copies). When done:
  `cd DL\work; $env:PYTHONPATH='Src'; ..\.venv\Scripts\python.exe -m phantomjam.stage8.import_eval --fetch`.
  Data check: HPC pairs/events_v4 are content-identical to ours (max |Δa| 1.1e-13 = scipy savgol vs our numpy shim;
  no_label_reason differs only in NaN encoding) → the cf baseline and our models share the same data.
- 2026-12-01: LOCAL GPU via WSL (Smart App Control blocks torch on Windows only): `wsl -d Ubuntu -- /home/anvay_4/dl_gpu/bin/python`
  (torch 2.14.1+cu130, RTX 5070). Small-op latency ~80 µs → train batched ensembles, not single nets.
  Transformer assessment (reasoned, pre-registered): unlikely to beat SOTA (history/lag gave no gain in Stage 2; the win
  came from controller identity; tiny data). Run ONE falsification test T-attn30 (rule: advance only if dev ens ≥ V-ft dev
  ens .953 + .02). Stage 9 dispatched: torch verification of U-roll/V-ft on local GPU, then T-attn30, then cf-GRU/LSTM-T.
- 2026-12-01: OVERNIGHT queue (OVERNIGHT_PLAN.md, package stage10, items I1–I9, ~120 CPU-h) launched via
  `scripts/run_overnight.ps1`; it waits for REPAIR_DONE + stage9/STAGE9_DONE.txt, then runs unattended →
  work/Results/stage10/OVERNIGHT_SUMMARY.md + OVERNIGHT_DONE.txt. Next agent: read ONLY that summary first.
  Also pending: HPC Stage 8 jobs 18669/18670 (fetch with stage8.import_eval --fetch).
- 2026-12-01: Stage 9 DONE (verified by Opus): torch GPU re-implementation reproduces V-ft (dev ens .954 vs numpy .953;
  test .918 vs .929; V-ft-T vs cf +.039 [.006,.060]) → V-ft gain is not a numpy-engine artifact. T-attn30 transformer
  does NOT advance (dev +.002 [−.023,.025]; test .520 — human nets unstable in closed loop). Removing vehicle token costs
  −.088 dev. cf-GRU/LSTM-T (Task 3) not run. Reports work/Results/stage9/{VERIFY,ATTN}_REPORT.md.
- 2026-12-01 12:34: OVERNIGHT DONE (work/Results/stage10/OVERNIGHT_SUMMARY.md, 17 steps ok, 0 failed). **Nothing advances; V-ft
  stays the headline model.** A3 shrink, B2 bound (30 collisions), A2 leader/pair, B1 softplus/silu, C2 AR(1)-likelihood
  (dev −.009, 0 collisions — closest), A4 V-ft+V-emb ensemble, A5 isotonic calibration all fail the pre-declared rule.
  Noise audit: the "corrected" target arm (a − δ/Δt) produces false-stable margins (stable share .58 vs clean .02, test ρ .46)
  while sham does not → the GNS correction, not noise per se, causes unstable→stable misclassification; D1 predicted
  healthy shift FALSIFIED. AR(1) replay: per-draw ρ < deterministic, mean D̂ biased up (+.004). Noise ceiling test ≈ .995
  (V-ft .929 not at ceiling). Margin R4 (ACC-min less stable than ACC-max) V-ft 4/5 seeds; R5 1/5.
- Stage 5 comparators: cf-GRU64/LSTM64 collapse on test (ens −.06/.82, human unstable); cf-MLP-jac ≈ cf (−.015 [−.048,.020]).
- Stage 7 control: U-ft/U-ft-x4 (same extra steps, no vehicle split) = U-roll; V-ft − U-ft CV-dev +.102 [.053,.169], test
  +.036 [.013,.060] → the V-ft gain is vehicle identity, not extra training. Stage 6 CV complete (5 seeds): V-ft CV-dev .834
  (human .515, ACC-min .894, ACC-max .105) vs U-roll .735.
- Stage 8 HPC torch replication: V-ft-T dev ens .951 vs numpy .953 (all seed means within numpy range). Three independent
  implementations agree.
- H1 hybrid (pre-declared in work/scripts_hybrid_h1.py; V-ft ACC + U-roll human): dev +.000, CV +.001 [−.003,.007], test +.001;
  does NOT replace V-ft (CV CI lo ≤ 0, collisions 3 > 2). Human CV improves .515→.758 but pooled ρ is ACC-min-dominated.
- If the machine restarts: rerun run_stage4.ps1 then run_stage5.ps1 (both resumable).

## 6. Open blockers
- B1: Siddharth's cf-baseline per-pair predictions (HPC `~/phantom-jam-gns/Results/runs/baseline5_cf_stability_mlp/predictions.json`)
  → put at `work/Inputs/cf_baseline_predictions.json` for a paired test against the stored SOTA.
- External datasets are OUT OF SCOPE (user rule). Robustness = AstaZero leave-one-run-out CV only.
- 2026-12-01 (Sonnet agent) STAGE 12 built (plan: STAGE12_PLAN.md): package work/Src/phantomjam/stage12 (causal, synth, sweep, run, summarize), Configs/stage12/{e1,e3}(+_smoke).toml, Tests/test_stage12_{core,smoke}.py (8 pass; smoke ~2 min), scripts/run_stage12.ps1 (waits for stage11 PIPELINE_DONE, then E2 synthetic noise -> E3 monotone noise audit [item id I5] -> E1 causal-target check; <=14 workers; est. ~38 CPU-h, ~3 h wall) -> work/Results/stage12/STAGE12_SUMMARY.md + STAGE12_DONE.txt. Next agent: read ONLY that summary.
