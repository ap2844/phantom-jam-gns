# Amended analysis: deviations and rules that cannot be applied as written

**Amended analysis.** This file covers event extraction under `Docs/prereg_amendment_1.md` (commit `f9df785`), run on 24 Nov 2026. It records every place where the amendment could not be applied as written, or where applying it leaves a later step without what it needs. Nothing here changes a definition, a threshold or a label: every rule was applied as the amendment and its operational readings say, and the run continued. The registered analysis and its deviations are in `Results/events/` and are unchanged.

## V1. Six v1 events do not keep their v1 windows

**Rule:** A1 says slowdowns that recover within 60 s keep their v1 windows, and also that merging is as before (A1 reading 6: overlapping windows merge, over both kinds of event).

**What the data give:** six recovering slowdowns on 4 Jul, analysed in v1 as `2019-07-04_platoon6_e001`, `e002`, `e004` and `2019-07-04_platoon7_e001`, `e002`, `e003`, are followed within their window by a held step-down. Their windows overlap, so each pair merges into one v2 event (`2019-07-04_platoon6_v2e001`, `v2e003`, `v2e005`; `2019-07-04_platoon7_v2e001`, `v2e003`, `v2e004`; window rule `mixed`), whose window ends 20 s after the leader reaches the bottom of the step.

**Consequence:** the two sentences of A1 conflict for these six events. Merging was applied, as reading 6 fixes. Their 24 pairs are measured on the merged window, not the v1 window. The other 27 v1 events keep their v1 windows and reproduce the v1 D of all 108 of their pairs exactly.

## V2. The 20 s margin is too short for human followers on a step

**Rule:** A1: the dip window ends 20 s after the leader first arrives within 0.5 m/s of its minimum (margin from `Checks/c7_search_margin.py`, which assumed delays of up to 3 s per car).

**What the data give:** in the human runs the followers are still slowing when the window closes. On a held step, the last car's own fall can start 15 s or more after the leader's (figure `astazero/figures/event_2019-07-04_platoon10_v2e004.png`). The follower minimum falls in the last 5 s of the window (the prereg 4.3 flag) for **19 of 28 human pairs**, 4 of 20 ACC-max pairs and 6 of 188 ACC-min pairs. For 13 pairs it is the very last sample of the window.

| Type | Labels at 1.05 (grows / dies / dead band) | Flagged | Without flagged pairs |
| --- | --- | --- | --- |
| human | 5 / 18 / 5 | 19 | 2 / 5 / 2 |
| ACC-max | 9 / 3 / 8 | 4 | 7 / 3 / 6 |
| ACC-min | 151 / 2 / 35 | 6 | 147 / 2 / 33 |

13 of the 18 human "dies" labels are flagged pairs. For a flagged pair the depth stops at the window edge rather than at the follower's own minimum. D is then too small, and "dies" can be an artefact of truncation rather than attenuation.

**Consequence:** the rule was applied as written. The v2 human labels, and anything scored on them, must be reported next to the prereg 4.3 sensitivity analysis (flagged pairs excluded). Every v2 summary gives both. Changing the margin would be a second amendment, made after the v2 labels were seen. It would have to say so and could only rest on a leader-only or follower-timing argument that does not use D. Not changed here.

## V3. Other campaigns pass A2 but give almost no analysable events

**Rule:** A2: the r ≥ 0.99 check per pair; a file with a pair at r < 0 is excluded whole. The pair-table rules of prereg 2.1 are unchanged.

**What the data give:**

| Campaign | A2 verdict | Passing pairs | Rows of passing pairs kept by prereg 2.1 | Slowdowns | Analysed events | Pairs with D |
| --- | --- | --- | --- | --- | --- | --- |
| Casale | passes | 9 of 9 | 30.3% | 59 | 1 (15 need a dropped sample) | 1 |
| ZalaZONE | passes (1 file excluded, r < 0) | 136 of 520 | 51.0% | 82 | 1 (46 need a dropped sample) | 0 |
| JRC low speed | passes | 11 of 35 | 0% | 41 | 0 (18 need a dropped sample) | 0 |
| Vicolungo | passes (4 files excluded, r < 0) | 4 of 48 | 0% | 9 | 0 (3 need a dropped sample) | 0 |
| Cherasco | no pair with r ≥ 0.99 | 0 of 15 | – | – | – | – |
| One vehicle, multiple drivers | no gap column | – | – | – | – | – |

The pair-table rules remove most of these pairs' samples, even for pairs whose pooled r passes. The |ṡ − Δv| ≤ 0.2 m/s check drops scattered samples, and the 60 s minimum fragment then drops the pieces between them. An event whose window contains a dropped sample of any analysed pair is excluded (prereg 3.4, applied to passing pairs only, A2 reading 2). JRC low speed and Vicolungo keep no row at all. ZalaZONE's one analysed event has all four passing pairs behind a direct leader that dipped by less than 1 m/s (prereg 4.2), so it has no D.

**Consequence:** A2 is applied as written, but the amended analysis has no usable held-out campaign: one labelled pair (Casale, ACC-min, grows) outside AstaZero. Results are AstaZero in practice. Not changed.

## V4. Fewer than six figures for some campaigns

Six random analysed events (seed 0) are plotted for AstaZero. Casale and ZalaZONE have one analysed event each, so one figure each. JRC low speed and Vicolungo have none.

## V5. Scoring (A3): two points A3 does not settle

These concern Person 2's scoring stage, not event extraction. They are listed so the team can decide them before any D̂ is seen.

1. **Constant baselines.** Baseline 1 (controller type only) gives one D̂ per type, so its Spearman is undefined within a type. A3 says "above every baseline's" and does not say how an undefined value counts. `phantomjam.evaluate.pass1_v2` returns "undecided" in that case rather than choosing. Over the pooled AstaZero test set (three types) baseline 1 is not constant, so the overall comparison is defined.
2. **Within-type judging.** A3 gives the Pass 1 v2 rule on "test pairs" and names no within-type rule. `score_v2` reports Spearman and MAE overall and per type, and AUROC and balanced accuracy only where the small-type rule is met.

## Not deviations, but worth knowing

- **AstaZero counts.** 109 slowdowns: 58 recovering, 40 non-recovering that hold, 2 that do not hold (both platoon6: the leader goes from 27.2 to about 16.4 m/s and is more than 1 m/s above that low point again 8 to 9 s after reaching it), 9 truncated. 70 events after merging, 13 of them merged (28 slowdowns absorbed); 59 analysed, 10 need a dropped sample, 1 crosses the platoon4 cut. Window rules of the 59: 27 v1, 26 held, 6 mixed.
- **Every type now has events**: human 7 (4 test), ACC-max 5 (2 test), ACC-min 47 (15 test, 4 validation).
- **Test set at 1.05:** 84 scored pairs with D from 21 events; 62 grow and 10 die, from 20 and 5 events. The pooled test set meets the small-type rule (wide-interval flag, under 20 dying pairs); no single type does. The ACC-min test pairs still have no dying pair (54 / 0 / 6). Without the flagged pairs of V2, the pooled test set has 59 growing and 4 dying pairs and no longer meets the rule.
- **Non-recovering followers.** 160 of 236 pairs have a follower not back within 1 m/s of its start level at the window end. This is expected: on a held step nobody returns.
- **Makridis.** 59 analysed events, against 39 or 102. Growing pairs (D > 1) by position 48 / 48 / 48 / 50, 194 of 236, against 39 / 22 / 31 / 23, 115 of 156. Our events now include the 4 Jul perturbations Makridis analysed, so the overlap is larger than in v1. It is still a sanity check.
- **Event ids.** v2 events are numbered `{run_id}_v2e{NNN}` so they cannot be mistaken for v1 ids. Mixed-type events would get one scoring unit per type in `unit_id` (prereg 4.6); none occurred.
