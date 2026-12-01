# Deviations and rules that cannot be applied as written

`Docs/prereg.md` (commit `52e0b57`) is not changed. This file records, after event extraction on 24 Nov 2026, every place where a pre-registered rule could not be applied as written or where applying it leaves a later step without the data it needs. Nothing here alters a definition, a threshold or a label.

## Event extraction itself: no deviation

Every rule in sections 3 to 5 of the prereg was applied as written, to AstaZero, the only campaign that passes the data-quality rules. No threshold, window or rule was changed, and no event, pair or campaign was added or removed by hand. Counts: `Results/events/astazero/summary.md`.

No other campaign passes (prereg section 1.2), so no events were extracted for any other campaign. The rules for held-out campaigns (sections 1.3, 2.6, 4.6) had nothing to act on.

## D1. Pass 1 cannot be evaluated on the primary test set

**Rule:** Pass 1 is judged by AUROC (or balanced accuracy) on the primary label and the test set of `by_run_time_blocks`, overall and within judged types (prereg 7.1).

**What the data give:** the test set holds 11 events and 44 labelled pairs, all ACC-min from 2019-07-05_platoon1. **All 44 grow, at every threshold** (1.05, 1.02 and 1.00). There is no dying pair, so AUROC and balanced accuracy are undefined (`score()` returns NaN), overall and for ACC-min.

**Consequence:** Pass 1 as written cannot be evaluated. It is neither met nor failed. The prereg is not changed. Any substitute (for example scoring on the training events by cross-validation, or on `lovo`) would be a new analysis and must be reported as a deviation, decided by the team, before any model's D̂ is seen.

**Also relevant:** over all 33 analysed events, 123 of 132 pairs grow at 1.05, 2 die and 7 fall in the dead band. Both dying pairs are the BMW(X5) at position 3 in two platoon6 events (training split). At 1.00, 129 grow and 3 die. Under `lovo`, only the BMW fold contains any dying pair (2, from 2 events). It is below the small-type thresholds, so that comparison cannot be judged either.

## D2. Human and ACC-max have no events

**Rule:** results are reported overall and within each controller type; the small-type rule decides which types are judged (prereg 8).

**What the data give:** all 33 analysed events are ACC-min. On 4 Jul the leader's deliberate perturbations (from about 25 to 16 m/s, or 27 to 13 m/s) hold the lower speed for 69 to 297 s (median 98 s) before returning, so they are non-recovering under the 60 s recovery rule (prereg 3.1): all 42 non-recovering slowdowns are 4 Jul perturbations of this kind, and none reaches standstill. Apart from one slowdown per file cut off by the end of the recording ("truncated", 9 in all), they are every slowdown in the human runs (platoon3, platoon10), the ACC-max run (platoon4), platoon5, the validation run (platoon8) and the test run platoon9. Only platoon6 (4 events) and platoon7 (3 events) give events on 4 Jul; 26 come from 5 Jul.

**Consequence:** no within-type result exists for human or ACC-max, and the ACC-max time-block test (section 5) contains no event. The small-type rule is not met by any type (ACC-min test: 44 growing, 0 dying pairs). The per-type baselines for human and ACC-max can still be fitted on chunks (baselines 3, 4 and 5), but there is nothing to score them on. Not changed.

## D3. Validation run has no events

platoon8 gives no event (its four complete slowdowns are non-recovering; a fifth is truncated at the end of the file). Nothing in the prereg scores the validation run on events, and baseline 5's early stopping uses the chunk loss, so this affects no rule. Recorded for completeness.

## D4. Training labels are almost one-class

Baselines 1 and 2 are fitted on labelled training pairs (prereg 7.3): 79 grow, 2 die and 7 are in the dead band at 1.05. Both baselines can be computed as written, but baseline 2's cut h* is set by two dying pairs. Not changed.

## Not deviations, but worth knowing

- **Merging.** 22 recovering slowdowns were absorbed into 7 merged events. The longest, 2019-07-05_platoon1_e001, chains 17 slowdowns over 646 s; it is excluded because its window contains a dropped sample. The prereg sets no cap (section 3.3).
- **Non-recovering followers.** 42 of 132 pairs have a follower that is not back within 1 m/s of its start level at the window end. No follower minimum falls in the last 5 s of a window. The sensitivity analysis without these pairs (prereg 4.3) is for the scoring stage.
- **Makridis.** 33 analysed events, against 39 (Table 3) or 102 (Table 2 sum). Makridis analysed the 4 Jul perturbations that our 60 s recovery rule classes as non-recovering, so the two event sets overlap little.
