# Stage 4 report — disturbance-fidelity (amplification) loss + leave-one-run-out CV (2026-12-01)

Configs: U-roll-D{0.3,1,3} = U-roll + λ_D·mean(log D̂ − log D)² over TRAIN events (soft-min dip, τ=.05).
CV: U-roll vs U-roll-D1, 7 folds (ACC-min: 5 true run-level folds; human/ACC-max: blocked leave-one-event-out
within their single run — weaker, ACC-max fold e003 has a flagged val-chunk overlap).

| Config (ensemble) | dev* pooled | CV-dev pooled | CV-dev ACC-min | test pooled / MAE | test ACC-min | test non-pos-gap (ens) |
|---|---|---|---|---|---|---|
| U-roll | .831 | .735 | .782 | .893 / .040 | .810 | 2 |
| U-roll-D0.3 | .856 | — | — | .886 / .041 | .809 | 4 |
| U-roll-D1 | .880 | .819 | .786 | .898 / .039 | .824 | 11 |
| U-roll-D3 | .890 | — | — | .898 / .038 | .816 | 12 |
*dev includes the training events whose D is now a training target ⇒ in-sample, not used for selection.

Paired (D1 − U-roll, ensemble): CV-dev pooled +.084 [−.019, .226]; **CV-dev ACC-min +.004 [−.027, .042]**;
test pooled +.005 [−.020, .028]; test ACC-min +.013 [−.032, .054]. Non-positive gaps on test rise from 2 to 11.

Verdict (kill criterion in LONG_TERM_PLAN.md): **C1 does not advance.** The apparent gain is in-sample; the
honest out-of-run CV shows no ACC-min gain, the pooled CV gain rides on 12 ACC-max pairs with weak CV, test is
flat, and feasibility gets worse (the loss rewards deep dips, some of which become collisions).
Side finding: U-roll's CV-dev ACC-max Spearman swings −.10…+.65 across seeds — the small controller groups are
the dominant source of pooled-score variance.
