# Amended analysis (2): deviations and rules that cannot be applied as intended

**Amended analysis (2).** This file covers events v3 under `Docs/prereg_amendment_2.md` (commit `8c0e52e`), run on 24 Nov 2026 after that commit. It records every place where the amendment's rules, applied as written, give results its justification did not foresee, and every choice the amendment text left open. Nothing here changes a definition, a threshold or a label: every rule was applied as the amendment and its operational readings say. Results with flagged pairs excluded are added as reporting only, the same way prereg 4.3 handles flagged pairs. No D̂ exists. v1 (`Results/events/`) and v2 (`Results/events_v2/`) are unchanged, and both rebuild byte for byte (`Tests/test_events_v3.py`; every v1 and v2 parquet and summary was re-hashed after the v3 code was added).

## W1. The 0.5 m/s rise sometimes stops a search before the car's lowest point

**Rule:** A5: the search stops when the follower's speed first rises 0.5 m/s above its running minimum (from t_arr′, reading 3), and that running minimum is the dip.

**What the data give:** a 0.5 m/s rise does not always mark the end of a car's dip. Some cars rise 0.5 m/s, then fall further: a human driver closing up to a lagging leader, or a far-back ACC car whose own fall starts after a small wobble. Such a car's v3 dip stops at the wobble. Flagged pairs are those where the follower, or its direct leader, goes more than 0.5 m/s below its v3 dip before the cap:

| Type | Pairs with D | Flagged | 1.05, v3 | 1.05 without flagged | Test: 1.05, v3 | Test: without flagged |
| --- | --- | --- | --- | --- | --- | --- |
| human | 26 | 13 | 6 / 14 / 6 | 4 / 6 / 3 | 4 / 9 / 3 | 3 / 4 / 1 |
| ACC-max | 20 | 2 | 8 / 5 / 7 | 8 / 3 / 7 | 4 / 1 / 3 | 4 / 1 / 3 |
| ACC-min | 188 | 10 | 151 / 6 / 31 | 147 / 2 / 29 | 53 / 1 / 6 | 53 / 0 / 6 |

Five position-5 ACC pairs change from v2 to v3 because of this:

| Event | Pos | Type | Split | D, v2 | D, v3 | Car 5 goes lower by (m/s) |
| --- | --- | --- | --- | --- | --- | --- |
| 2019-07-04_platoon4_v2e001 | 5 | ACC-max | train | 0.976 | 0.904 | 0.61 |
| 2019-07-04_platoon4_v2e003 | 5 | ACC-max | train | 1.086 | 0.516 | 6.64 |
| 2019-07-04_platoon6_v2e004 | 5 | ACC-min | train | 1.314 | 0.455 | 4.05 |
| 2019-07-05_platoon1_v2e003 | 5 | ACC-min | test | 1.076 | 0.367 | 6.44 |
| 2019-07-05_platoon2_v2e005 | 5 | ACC-min | train | 1.153 | 0.501 | 3.54 |

So the ACC "dies" counts that rise from v2 to v3 (ACC-min 2 → 6, ACC-max 3 → 5) are mostly these pairs, and so is the one ACC-min dying test pair. 8 of the 14 human "dies" are flagged pairs.

**Consequence:** the rule was applied as written. Every v3 summary also gives labels with the flagged pairs excluded (columns `lower_before_cap`, `foll_lower_before_cap` and `lead_lower_before_cap` in `events_v3.parquet`). **The pooled test set meets the small-type rule under v3 (61 grow, 11 die, from 20 and 6 events; wide interval), but not without the flagged pairs (60 grow, 5 die, from 19 and 3 events).** Its dying class rests on flagged pairs, as v2's did on V2's. Anything scored on v3 must be reported next to this sensitivity. A stop rule robust to wobbles would need a third amendment, made after the v3 labels were seen. None is planned.

## W2. A5 reading 3 (the stop test applies from t_arr′) carries much of the result

**Rule:** A5 says the search runs "from the leader's fall start until the follower's speed first rises 0.5 m/s above its running minimum". Reading 3, fixed in the amendment before any v3 output, starts the stop test at the leader's arrival t_arr′. Its reason was leader timing only: merged dip-then-step events, and later cars still at their start level. Claude chose this reading. The amendment's own A5 text did not say it.

**What the data give:** read literally (stop test and running minimum from t_fall; column `D_a5_literal`), most searches stop during the leader's own fall. The literal label at 1.05 differs from v3 for 7 of 20 ACC-max, 79 of 188 ACC-min and 11 of 26 human pairs with D. Literally, ACC-min would read 98 grow / 41 die / 13 dead band, with 36 pairs without D (direct leader below the floor). The v3 count is 151 / 6 / 31. On the synthetic merged event (`Tests/test_events_v3.py`) the literal reading gives D ≈ 3/8 for a neutral platoon whose true D is 1.

**Consequence:** none: reading 3 is part of the committed amendment. It is listed here because it is the decision with the largest effect that the amendment's A5 text did not settle.

## W3. t_arr′ differs from A1's t_arr for 15 of 26 held events

**Rule:** A5 reading 2: "For a held event t_arr′ equals A1's t_arr unless plateau ripple puts the window minimum elsewhere."

**What the data give:** 15 of the 26 held events differ. t_arr′ is always earlier, by up to 2.7 s (median of the 26: 0.25 s). A1's minimum is taken over [t_fall, t_hit + 60 s], while the window ends at t_arr + 20 s, and the leader keeps drifting slightly lower on the plateau after that. So the window minimum sits higher and is reached earlier. The prediction in reading 2 understated how often this happens.

**Consequence:** applied as written. The caps of those events are up to 2.7 s earlier than they would be with A1's t_arr. This is small against a 60 s cap.

## W4. Truncated pairs

One follower is still falling at its cap: `2019-07-04_platoon3_v2e003`, position 3 (human, training). It drifts down slowly over the whole plateau and is at its lowest at the cap, which coincides with the leader's next step up. No search ended at missing data. The pair behind it (position 4) has no D because of its direct leader (`direct_leader_truncated`). Everything else: 234 of 236 AstaZero pairs have a D (v2: 236). The low-point check of A8 (search ended without a rise, low point in its last 5 s) flags only this one truncated human pair. Under v2 the corresponding flag covered 19 human, 4 ACC-max and 6 ACC-min pairs.

## W5. Figures

The six v2 figure events are drawn again, plus three human events not among them (seed 0). Six human events were eligible (platoon10 v2e001, v2e003, v2e005; platoon3 v2e002, v2e003, v2e005), and the draw picked all three from platoon3, training split. One of them is the truncated event of W4. Casale and ZalaZONE have one figure each, and JRC low speed and Vicolungo none (as v2, V4).

## Settled here: V5 (A7)

`phantomjam.evaluate.pass1_v2` now judges the pooled test set only. Given `score_v2()` tables, it reports each type's Spearman, MAE and AUROC with counts and intervals under `within_type`, with `judged = False`, and marks a constant baseline's within-type Spearman as `"undefined"`. An undefined pooled baseline Spearman still returns `passed = None` with the reason. It cannot arise for baseline 1 unless every type has the same training share.

## Not deviations, but worth knowing

- **A6 floor.** No AstaZero pair is removed by either floor: the smallest direct-leader depth is 2.57 m/s under both v2 and v3. In ZalaZONE's one analysed event, 1 m/s would remove 4 pairs (positions 4, 5, 9, 10) and 0.75 m/s removes 1 (position 9). ZalaZONE therefore gains 3 labelled pairs (ACC-max, 1 / 1 / 1 at 1.05). Casale, JRC low speed and Vicolungo are unchanged from v2.
- **Choices the amendment did not settle, made in code (no effect on any AstaZero label):** v3 events keep their v2 ids (the events are the same, and the file names say v3). The A8 low-point check is read as stated in reading 6. "Still falling" uses a strict comparison: the end sample is below every earlier sample. 3.4% of consecutive AstaZero speed samples repeat exactly, so a tie on a plateau would otherwise count as falling. The controller-change check stays on the A1 window (reading 1). The search never reaches the platoon4 cut (latest training search end 707.4 s, cut 861.4 s; none enters the 60 s buffer).
- **Pass 2 population** (ACC-min test pairs labelled grows): v1 44, v2 54, v3 53. The pair lost is `2019-07-05_platoon1_v2e003` position 5 (W1).
- **Counts.** AstaZero: 59 analysed events and 236 pairs (as v2), 234 with D. At 1.05: 165 grow / 25 die / 44 dead band (v2 165 / 23 / 48). Test set: 21 events, 84 scored pairs with D, 61 / 11 / 12. Validation (platoon8): 4 events, 16 pairs.
