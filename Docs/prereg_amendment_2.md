# Pre-registration amendment 2

**Written 24 Nov 2026**, after the v2 event labels under `Docs/prereg_amendment_1.md` (commit f9df785) were seen on AstaZero, and before any model or baseline prediction: no D̂ exists for any pair. v1 (the registered analysis, `Docs/prereg.md`, commit 52e0b57) and v2 (the amended analysis under amendment 1) remain reported as they were registered. Nothing here changes them or their outputs in `Results/events/` and `Results/events_v2/`.

`Docs/prereg.md` and `Docs/prereg_amendment_1.md` are not edited. Everything they fix that this amendment does not name stays as they fix it. The commit that adds this file alone (message "prereg amendment 2") is the amendment's time stamp. When it was committed, no v3 event table, dip, D or label existed. v3 outputs go to `Results/events_v3/` and are labelled "amended analysis (2)" everywhere ("amended (2)" in the deck).

What had been seen: the v2 labels, and `Results/events_v2/deviations.md` V2. Under v2 the follower minimum falls in the last 5 s of the window for 19 of 28 human pairs, and 13 of the 18 human "dies" labels are such pairs. The changes below rest on follower timing, leader timing and a synthetic noise check. None of them uses D or a label. The operational readings were fixed on the same grounds, before any v3 output.

## A5. Follower-driven dip window

For each follower, search for its dip from the leader's fall start until the follower's speed first rises 0.5 m/s above its running minimum; that running minimum is the dip. Cap: the leader's first arrival within 0.5 m/s of its minimum plus 60 s. A follower still falling at the cap gets no D and no label and is counted as truncated. Start levels and the leader's depth are unchanged from amendment 1.

**Justification (label-free):** `Checks/c7_search_margin.py` assumed response delays of up to 3 s per car. That fits ACC but not human drivers, whose last car can start to fall 15 s or more after the leader. A fixed margin after the leader's arrival therefore cuts off slow dips.

**Operational reading, fixed here before any v3 output exists:**
1. A5 applies to every v2 event that amendment 1 analyses: v1-window, held and mixed. The events themselves are unchanged and keep their v2 event ids: detection, the hold, merging, the A1 window [t_fall − 5 s, window end], and that window's use for "truncated", "needs a dropped sample" and the split assignment (prereg 3.4 and 5). A5 changes only how each follower's dip is measured.
2. **"The leader"** is the platoon leader (car 1). Its start level (mean over [t_fall − 5 s, t_fall)) and depth (start level minus its minimum over [t_fall, window end]) are those of A1. That minimum is "its minimum". t_arr′ is the first sample at or after t_fall with leader speed at or below that minimum + 0.5 m/s. The cap is t_arr′ + 60 s. For a held event t_arr′ equals A1's t_arr unless plateau ripple puts the window minimum elsewhere, and the number of events where they differ is reported. Using the depth's own minimum gives one rule for v1-window, held and mixed events.
3. **Each follower (car p ≥ 2) is measured once, on its own recorded speed.** Its start level is its mean over [t_fall − 5 s, t_fall), as in A1. Its running minimum runs from t_fall. The stop test applies from t_arr′ on: the search stops at the first sample k ≥ t_arr′ at which the car's speed is at least 0.5 m/s above its lowest speed over [t_arr′, k]. The dip is the car's lowest speed over [t_fall, k_stop], and its depth is start level minus dip. **Reason (leader timing only):** before t_arr′ the leader is still falling towards its lowest point, so a follower's rise then does not end its response to that point. Without this reading, a merged event made of a recovering dip followed by a held step (`Results/events_v2/deviations.md` V1, six events) would stop the search after the first, shallower dip, while the leader's depth is measured at the step. A later car still at its start level at t_arr′ would also be cut off by a rise left over from the first dip.
4. **D = follower depth ÷ direct-leader depth.** For pair 2 the direct leader is car 1, with the depth of reading 2. For a pair p ≥ 3 the direct leader is car p − 1, with its own depth under reading 3. That is the same number as in pair p − 1, so no car's dip is measured two ways. Where car p − 1 is not a passing pair (A2, other campaigns), its speed is taken from pair p's leader column.
5. **End of the search and truncation.** The search ends at k_stop. If no stop occurs, it ends at the cap, or earlier if the car's speed is missing before the cap (sample dropped from the pair table, a break in the file, or the end of the file); it then runs to the last sample before the gap. **"Still falling at the cap"** means that the search reached its end without a stop and the car's lowest speed over [t_fall, end] is at the end sample itself. Such a follower gets no D and no label (`follower_truncated`). A pair whose direct leader is in that state gets no D either (`direct_leader_truncated`), because its denominator is not measured. Both are counted per type, and the cases that ended at missing data before the cap are counted separately. A follower whose search reaches the cap with its lowest speed earlier (a held plateau) keeps that lowest speed as its dip.
6. **Flags and side measures (prereg 4.3, 4.4) under the new window.** "Low point in the last 5 s" (repeated as A8 asks): the search reached its end without a stop, and the car's lowest speed falls in the last 5 s before that end. Truncated followers are a subset. "Not recovered": the car is not back within 1 m/s of its start level at the last sample of its search. Makridis Eq. 6 and Ciuffo L∞ are computed for each follower over [t_fall, end of its search], and for car 1 over its A1 dip window. Prereg 4.3's sensitivity analysis (labels with the flagged pairs excluded) is reported, as in v2.
7. The split assignment stays with the A1 window. A search can run past its window by at most 60 s (t_arr′ is at or before the window end), so a platoon4 training event's search can reach into the 60 s buffer but never past the cut. The not-scored rule (pre-fall speed below 2 m/s), the controller-change rule, the thresholds 1.05, 1.02 and 1.00, the dead band and the small-type rule are unchanged.

## A6. Direct-leader dip floor

The 1 m/s minimum direct-leader dip (`Docs/prereg_rationale.md`, Decisions log entry 9; prereg 4.2; A1 reading 7) is replaced by **0.75 m/s**, the floor found by `Checks/c8_dip_floor.py` (commit 5d9639c). Its rule was fixed before c8 was run: the floor is the smallest of the dips 0.5, 0.75, 1.0, 1.5 and 2.0 m/s whose 95% range of D under true D = 1, at 2 cm/s speed noise, stays within 1 ± 0.05. c8 uses the method of c6, part 1, unchanged: a 20 s recovering cosine dip, independent white noise on both cars, 20000 draws, seed 0. It is synthetic and used no label.

| Leader dip (m/s) | 95% range of D, 2 cm/s | Within 1 ± 0.05 | 95% range of D, 5 cm/s | Within 1 ± 0.05 |
| --- | --- | --- | --- | --- |
| 0.5 | 0.946 to 1.058 | no | 0.889 to 1.128 | no |
| 0.75 | 0.962 to 1.040 | yes | 0.918 to 1.091 | no |
| 1.0 | 0.970 to 1.031 | yes | 0.935 to 1.071 | no |
| 1.5 | 0.979 to 1.021 | yes | 0.954 to 1.050 | yes |
| 2.0 | 0.984 to 1.016 | yes | 0.964 to 1.038 | yes |

**Justification:** the floor is set by the measured noise band, not by judgement. Noise alone must not be able to move a pair with D = 1 out of the dead band of the primary label.

**Operational reading:** the floor applies to the direct-leader depth of A5 reading 4. Pair 2 is never affected, because the platoon leader always dips by at least 2 m/s. The floor is checked after the controller-change and truncation rules, so a pair removed by the floor is one that would otherwise have had a D.

## A7. Pass 1 v2 judged on the pooled test set only

Pass 1 v2 (A3) is judged on the pooled test set only. Within-type Spearman, MAE and AUROC are reported with counts and intervals, not judged. Baseline 1's within-type Spearman is reported as undefined. This settles deviation V5 (`Results/events_v2/deviations.md`): V5.1 and V5.2 both concern within-type judging, which no longer exists.

**Operational reading:** "passed" means that, on the pooled AstaZero test set, the model's Spearman lower bound is above 0 and its point estimate is above each of the five baselines' pooled point estimates. If a baseline's pooled Spearman is undefined, the verdict is reported as undecided with the reason. This cannot happen for baseline 1 unless every type has the same training share. For the amended analysis (2), Pass 1 v2 is scored on the v3 D of A5 and A6. Scores on the v2 D are reported alongside, and the registered `score()` on v1 stays reported as the registered analysis. AUROC and balanced accuracy are reported where the pooled test set meets the small-type rule, as in A3.

## A8. Reporting

v3 is reported alongside v1 and v2. For both the old (1 m/s) and the new (0.75 m/s) floor, the pairs removed by the floor are counted per position and per type. Truncated pairs are counted per type. The v2 check "low point in the last 5 s of the window" is repeated under the new window (A5 reading 6).

**Operational reading:** floor counts use the v3 direct-leader depths. Labels at 1.05, 1.02 and 1.00 are given per campaign, controller type and headway setting, for all pairs and for the test set. The small-type rule is reported for the pooled test set and for each type. Each pair's v3 label is compared with its v2 label. Pass 2's rule is unchanged (prereg 7.2); its amended (2) population, the AstaZero ACC-min test pairs labelled grows under v3, is reported next to the v1 and v2 populations.
