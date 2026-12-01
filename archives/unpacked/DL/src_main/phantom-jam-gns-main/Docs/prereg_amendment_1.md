# Pre-registration amendment 1

**24 Nov 2026.** Made after event labels under Docs/prereg.md (commit 52e0b57) were seen on AstaZero (33 events, 129 of 132 pairs growing, no dying test pair), and before any model or baseline prediction exists. The registered analysis stays reported as such. Every change below is justified only by leader-only or data-quality facts, not by labels.

`Docs/prereg.md` is not edited. Everything it fixes and this amendment does not name stays as registered. The commit that adds this file alone (message "prereg amendment 1") is the amendment's time stamp. No v2 event, dip, D or label existed when it was committed. v2 outputs go to `Results/events_v2/`; `Results/events/` is never overwritten.

## A1. Event rule v2

A leader fall of at least 2 m/s within 10 s from its 5 s starting mean, as before, with no recovery requirement. The leader must stay within 1 m/s of its lowest speed for at least 10 s after reaching it. Depth is measured on the deceleration phase: window from the start-level window to the leader's first arrival within 0.5 m/s of its minimum plus 20 s (the margin from `Checks/c7_search_margin.py`); each car's depth is its own 5 s start mean minus its minimum in that window. Slowdowns that recover within 60 s keep their v1 windows. Merging, exclusions and dead band as before.

**Reason:** the 4 Jul perturbations hold the lower speed 69 to 297 s (median 98 s), a leader-only fact; Ciuffo et al. 2021 also analysed the deceleration phase only; `Checks/c5_label_check.py` shows D reads 1.00 for a stable platoon on a non-recovering step.

**Operational reading, fixed here before any v2 output exists:**
1. Detection of leader slowdowns is unchanged (prereg 3.2 steps 1 to 3 and 5, including the restart at t_hit + 60 s after a non-recovering slowdown).
2. A slowdown that recovers within 60 s of t_hit (prereg 3.2 step 4) is an event with its v1 window [t_fall − 5 s, t_rec + 20 s]. The hold condition does not apply to it.
3. For a non-recovering slowdown, the leader's lowest speed v_min is its minimum over [t_fall, t_hit + 60 s], the span on which step 4 judged it non-recovering. t_arr is the first sample at or after t_fall with leader speed ≤ v_min + 0.5 m/s. The hold holds if the leader's speed is ≤ v_min + 1 m/s at every sample of [t_arr, t_arr + 10 s]; "reaching it" is read as t_arr, because the sample of the minimum itself falls at an arbitrary point of the ripple on a held plateau (leader-only check on AstaZero: 40 of the 42 non-recovering slowdowns hold from t_arr, 37 from the sample of the minimum). A slowdown that fails the hold is counted and not analysed.
4. The event window of a held non-recovering slowdown is [t_fall − 5 s, t_arr + 20 s]: start level over [t_fall − 5 s, t_fall), dip window [t_fall, t_arr + 20 s], for every car (prereg 4.1 otherwise unchanged).
5. A slowdown whose 60 s recovery span runs past the end of its file or stretch (v1 "truncated") stays truncated: whether it recovers, and so which window applies, is unknown.
6. Merging as prereg 3.3, over both kinds of event: overlapping windows become one event, which keeps the first member's t_fall and start levels and ends at the last member's window end. Each event records which window rule each member used.
7. The direct-leader floor (1 m/s), the not-scored rule (pre-fall speed below 2 m/s), the non-recovering follower flags (4.3), the Makridis and Ciuffo measures (4.4), the thresholds 1.05, 1.02 and 1.00, and the split assignment by whole window (section 5) are unchanged.

## A2. Data quality per pair

The r ≥ 0.99 gap-rate check applies to each leader-follower pair instead of the pooled campaign; a campaign needs only a gap column, per-car speed and at least one follower. Any file with a pair at r < 0 is excluded whole (likely cars out of the listed order). Noise-audit claims stay AstaZero only.

**Reason:** the 0.99 threshold came from AstaZero's sensor; pooling let a minority of bad pairs exclude whole campaigns (ZalaZONE pooled 0.940, median pair 0.976, 26% of pairs at 0.99 or above).

**Operational reading, fixed here:**
1. A pair is a direct pair (Speed(p−1), Speed(p), IVS(p−1)) in one file. Its r is the one already computed by `phantomjam.audit_campaign` on the raw file before any cleaning rule (`Results/stats/<campaign>/audit.json`, `gap_check`): Pearson r of the 11-sample Savitzky–Golay gap rate against v_leader − v, samples with follower speed above 1 m/s. A pair with no r (too few samples) fails.
2. Only passing pairs of non-excluded files get D and labels. Failing pairs are counted per campaign. Events are still detected on the platoon leader (car 1) of the file. "Needs a dropped sample" (prereg 3.4) is checked on the passing pairs of the file only.
3. Each campaign other than AstaZero is reported on its own, every event as test (prereg 1.3). Mixed-type events are split into one scoring unit per type (prereg 4.6).

## A3. Scoring

Primary Pass 1 v2: Spearman rank correlation between predicted D̂ and measured D on test pairs, with a 95% interval from resampling whole events; passed if the lower bound is above 0 and the point estimate is above every baseline's. Also report the mean absolute error of D̂. AUROC and balanced accuracy are reported wherever a set meets the small-type rule.

**Reason:** labels are almost one-class, and the size of growth carries the information.

**Operational reading, fixed here:** test pairs are the scored pairs with a D in the test split of `by_run_time_blocks` on AstaZero, dead-band pairs included, since D itself is the target. The interval uses 1000 resamples of whole events within the vehicle × setting strata of `Configs/eval.toml` (seed 0), as prereg section 6. D̂ follows prereg 7.4 with the v2 windows of A1.

## A4. Reporting

v1 results stay as the registered analysis; v2 results are labelled "amended analysis" everywhere, including the deck.
