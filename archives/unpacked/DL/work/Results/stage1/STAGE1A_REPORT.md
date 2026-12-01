# Stage 1a report — single-factor ablation (numpy engine, 50 fits, 2026-11-30)

Source tables: `summary.csv`, `paired_summary.csv`, `paired_bootstrap.json` (same folder).
Dev = train+val events (150 pairs, 38 events; closed-loop D never a training target).
Test = frozen v4 test (84 pairs), historically seen ⇒ "development-informed historical comparison".

## Pooled Spearman / MAE (test) and dev, per config (seeds 0–4; ens = mean-D̂ of 5 seeds, secondary)

| Config | dev pooled (seeds) | dev ACC-min | test pooled (seeds) | test MAE | test ACC-min | test human | non-pos-gap (test, per seed) |
|---|---|---|---|---|---|---|---|
| Subhi monotone ckpts | .768–.784 | .69–.71 | .843–.859 | .053 | .71–.74 | .865–.885 | 0 |
| **M-roll** (numpy replication) | .772–.784 | .70–.72 | .849–.865 | .053 | .72–.76 | .856–.879 | 0 |
| M-roll-200 (budget ×2) | ≈ M-roll (only ACC-min seed 4 changed) | .71 | .849–.858 | .053 | .72–.75 | = | 0 |
| **U-roll** (sign constraint removed) | .795–.836 (ens .831) | .78–.81 | **.863–.892 (ens .893)** | **.041–.045 (ens .040)** | .80–.82 | .894–.909 | 0,1,0,0,2 |
| U-acc (no rollout loss) | .795–.844 (ens .825) | .79–.81 | .791–.858 (ens .839) | .045–.053 | .77–.81 | .89–.92 | **5–14** |
| cf-stability MLP (stored, unpaired) | — | — | .879 | .048 | .828 | .941 | 0 |

## Verified conclusions
1. **Replication gate passed.** The numpy M-roll reproduces Subhi's checkpoints (paired diff vs same-seed
   checkpoint: dev −.004 [−.011,.002]; test −.007 [−.017,.001]).
2. **The monotone (positive-weight) constraint is the bottleneck.** M-roll − U-roll on ACC-min: CI excludes 0
   for every seed on dev (−.08 to −.10) and on test (−.06 to −.08); ensemble test pooled −.037 [−.070,−.007],
   MAE +.013 [.009,.018]. Pre-declared rule (≥ .04 ACC-min) met on dev and test.
3. **Budget is not the issue** (M-roll-200 ≈ M-roll).
4. **Rollout loss matters for feasibility**: without it 5–14/84 test trajectories produce non-positive gaps;
   with it 0–2. U-acc vs U-roll on test pooled: ensemble −.054 [−.096,−.022].
5. U-roll ensemble numerically matches/exceeds the stored cf-stability result (.893/.040 vs .879/.048), but
   it is essentially the same model class (unconstrained independent MLP + rollout), so this is a
   *reproduction*, not a new method. Paired comparison vs stored cf still blocked (B1).
6. Weaknesses of U-roll: seed variance on ACC-max (2 test events) and human dev; 1–2 non-positive gaps in
   2/5 seeds — a physical-feasibility problem the next stage must not worsen.
