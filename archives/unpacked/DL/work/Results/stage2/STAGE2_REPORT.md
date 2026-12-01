# Stage 2 report — temporal & rollout-objective variants (105 fits, 2026-11-30)

Tables: `summary.csv`, `paired_summary.csv` (this folder). Reference = Stage-1 U-roll (dev ens .831, test ens .893/.040).
Decision rule (pre-declared in STAGE1_PLAN.md): advance iff dev ensemble pooled Spearman ≥ U-roll + .02 (≥ .851) etc.

| Config | dev ens pooled | dev ACC-min | test ens pooled / MAE | test ACC-min | test non-pos-gap (ens) | Verdict |
|---|---|---|---|---|---|---|
| U-roll (ref, Stage 1) | .831 | .800 | .893 / .040 | .810 | 2 | reference |
| U-hist30 (3 s history MLP, 4,645 p) | .834 | .789 | .873 / .040 | .738 | 1 | no advance |
| U-roll-h150 (150-step rollout) | .828 | .793 | .881 / .044 | .819 | 3 | no advance |
| U-roll-w2 (rollout weight 2) | .825 | .794 | .890 / .043 | .815 | 0 | no advance (ACC-max unstable across seeds) |
| U-lag (u-mode lag, +1 p) | .819 | .791 | .841 / .047 | .731 | 3 | no advance |
| U-hist10 (1 s history) | .813 | .761 | .846 / .047 | .683 | 0 | no advance |
| U-lag-teacher | .795 | .736 | .723 / .055 | .435 | 0 | no advance — shortcut confirmed |
| M-lag (monotone lag) | .766 | .708 | .812 / .049 | .651 | 0 | no advance (lag does not rescue monotone) |

Conclusions
1. No temporal or rollout-objective variant beats the memoryless unconstrained MLP on dev; test agrees.
2. Explicit history / acceleration lag do not add predictive information for D on AstaZero → temporal state is
   not the missing ingredient; GRU/LSTM are kept only as SOTA *comparators* (cf-stability panel).
3. Teacher-forcing the lag on smoothed recorded acceleration is harmful (ACC-min test .33–.55), as predicted.
4. Seed-to-seed spread (pooled dev .79–.84) is comparable to between-config differences ⇒ ensembling and
   better selection are the most promising low-risk levers; the metric-aligned loss (Stage 4) is the main bet.
