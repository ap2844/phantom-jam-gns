# Amended analysis (3): deviations and rules that cannot be applied as intended

**Amended analysis (3).** This file covers events v4 under `Docs/prereg_amendment_3.md` (commit `79e9d06`), run on 24 Nov 2026 after that commit. It records every place where the amendment's rules, applied as written, give results its justification did not foresee, and every choice the amendment text left open. Nothing here changes a definition, a threshold or a label. Sensitivities are reporting only. No D̂ exists. v1 (`Results/events/`), v2 (`Results/events_v2/`) and v3 (`Results/events_v3/`) are unchanged: the whole pipeline (pair tables, audits, stats, events v1 to v3, c8) was rebuilt from scratch after the v4 code was added. Every committed v1 to v3 summary, audit, drop report and stats file came out byte-identical (`git status` empty). Every v1 to v3 parquet kept its SHA-256 after the v4 runs. `Tests/test_events_v4.py` checks v1, v2 and v3 against golden hashes on synthetic data.

## X1. The pooled AstaZero test set no longer meets the small-type rule

**Rule:** prereg section 8 (at least 10 growing and 10 dying labelled pairs, each class from at least 5 units). A3 and A11: AUROC and balanced accuracy are reported only where a set meets it.

**What the data give:** under v4 the pooled test set has 63 growing pairs from 20 units and 7 dying pairs from 4 units. Under v3 it had 61 from 20 and 11 from 6. The 4 v3 dying test pairs that change (human `2019-07-04_platoon10` v2e001 pos 2, v2e003 pos 5 and v2e005 pos 3; ACC-min `2019-07-05_platoon1_v2e003` pos 5) are all W1 pairs, stopped at an early rise under v3. Their full dip moves 3 of them to the dead band and 1 to grows. This is the outcome W1 predicted: v3's dying class rested on flagged pairs. Over all pairs (train, validation and test), the pooled set meets the rule (171 grow from 56 units, 14 die from 11; wide interval). No single type meets it on the test set (human 5 grow / 6 die from 3 and 3 units; ACC-max 4 / 1; ACC-min 54 / 0).

**Consequence:** Pass 1 is judged on the Spearman rank correlation of A3, which does not need the rule. AUROC and balanced accuracy are **not reported** for the pooled v4 test set. They stay reported for v3 (amended (2)) with its W1 caveat. No rule is changed.

## X2. The next-slowdown boundary (A9 reading 3) ends many searches

**Rule:** A9 reading 3 ends a follower's search before the next leader slowdown's fall start, if that comes before the cap.

**What the data give:** the boundary ends 64 of 188 AstaZero ACC-min searches (none of the human or ACC-max ones), and 22 of 39 UGA searches (ACC-min 11 of 12). It ends none of CARMA1's 5. The 4 Jul and 5 Jul ACC-min runs, and UGA's oscillation profile, repeat slowdowns less than a minute apart. **The W1 check redone (A9 reading 10) flags 0 pairs** in every campaign and dataset: no follower or direct leader goes more than 0.5 m/s below its v4 dip between the boundary and the cap. So the boundary cuts off no lower point of the same response, only the response to the next slowdown, as its reason predicted.

## X3. CATS ACC has no analysed event

**Rules:** A1 events and merging; prereg 3.4 exclusions; A10 reading 6 (time-block split per run).

**What the data give:** 48 leader slowdowns pass event rule v2 (47 recovering, 1 held), and 32 are truncated. The test0501 sheets repeat a slowdown every minute or so, so overlapping windows merge: 12 events absorb 22 slowdowns, and the longest window is 366 s. Of the 26 events, 9 are truncated (the window runs past the end of the cars' common record), 9 need a dropped sample (the 10 Hz cars' logs start, stop and break at different times; `Docs/data_audit_cats_acc.md` section 8), and 8 cross the 70% cut or touch its buffer. None is analysed.

**Report only** (`summary.json`, `sensitivity_no_split`): with no time-block split, the 8 split-boundary events would be analysed, giving 11 pairs with D (at 1.05: ACC-min 2 / 0 / 0, ACC-mid 4 / 0 / 0, ACC-max 1 / 0 / 0, ACC-unknown 0 / 0 / 2, human 1 / 1 / 0).

**Consequence:** CATS ACC contributes counts only (all zero labelled pairs). The split is A10's and stays.

## X4. The time-block split removes a third of UGA's events and all of CARMA1's test set

**What the data give:**
- **UGA:** each experiment lasts about 8 minutes, and its windows are long. 12 of its 35 events cross the cut or touch the 60 s buffer, and 2 need a dropped sample. That leaves 21 analysed: 15 training and 6 test, with 39 pairs with D (test: 13). Report only: with no split, 33 events and 58 pairs with D (at 1.05 ACC-max 15 / 2 / 9, ACC-min 10 / 0 / 6, human 8 / 3 / 5).
- **CARMA1:** 15 leader slowdowns in the files with a passing pair give 7 events: 3 analysed, all **training**; 2 at the cut, and 2 needing a dropped sample. That is 5 pairs with D (ACC-min 3 / 0 / 1, CACC 0 / 0 / 1), with **no test pair**. Report only: with no split, 5 events and 8 pairs with D (ACC-min 5 / 0 / 1, CACC 0 / 0 / 2).

**Consequence:** the new datasets' test sets are small (UGA 13 pairs, CARMA1 none), so no new set meets the small-type rule and no AUROC is reported for any of them (A11). Counts and D distributions are reported. Under A12 the split cannot be changed.

## X5. ZalaZONE gains one labelled pair

Position 9 of `2019-10-08_dynamic_part3_v2e001` (ACC-max, test) had no D under v3, because its direct leader's v3 dip (stopped at a rise) was below the 0.75 m/s floor. Under R2 the direct leader's full dip clears the floor, and the pair reads D = 0.829 (dies). ZalaZONE at 1.05: v3 1 / 1 / 1, v4 1 / 2 / 1.

## X6. Label changes from v3 (AstaZero)

20 of the 234 AstaZero pairs with D change their 1.05 label (ACC-max 3, ACC-min 9, human 8). Every pair, with D under v3 and v4 and the reason, is in `astazero/summary.md`. Every change comes from a v3 search that stopped at a 0.5 m/s rise before the lower point, for the follower, for its direct leader, or both. 19 of the 20 are W1-flagged in v3. The exception (`2019-07-04_platoon4_v2e001` pos 3, ACC-max) went 0.21 m/s lower, under the 0.5 m/s flag. By class: dies → grows 5, dies → dead band 6, dead band → grows 5, grows → dead band 4. No pair changes between "has D" and "no D". The one truncated human follower (`2019-07-04_platoon3_v2e003` pos 3) and the pair behind it stay without D.

At 1.05, all pairs: human 8 / 9 / 9 (v3 6 / 14 / 6), ACC-max 10 / 3 / 7 (8 / 5 / 7), ACC-min 153 / 2 / 33 (151 / 6 / 31). Pass 2 population (ACC-min test pairs labelled grows): 54 pairs from 15 events (v1 44, v2 54, v3 53). The pair v3 lost, `2019-07-05_platoon1_v2e003` pos 5, is back (D 1.076).

## Choices the amendment did not settle, made in code

1. **"The next leader slowdown"** (A9 reading 3) is the first slowdown returned by the registered detection (`phantomjam.events.detect_slowdowns`, prereg 3.2) on the leader stretch that contains the event, with its fall start after the event's window end. Its end bound is the sample before that fall start. A search ended there has end reason `next_slowdown`.
2. **W1 check redone** (A9 reading 10): the same R2 search without the boundary, to the cap (data permitting). Flag at more than 0.5 m/s, as in v3.
3. **Label-change reasons** are written from the depth changes: follower and direct-leader depth under v3 and v4, plus the v3 search's end reason.
4. **Small-type sets reported:** test pooled; test per type; all pairs pooled and per type; test pooled without low-point-in-last-5 s pairs (openACC) and without W1-flagged pairs. Units are scoring units (prereg 4.6).
5. **Split per new dataset:** the runs listed are those with rows in the pair table. A run with passing pairs but no pair-table row (`cats_acc` test1124_test4) is not listed. Its events need a dropped sample anyway, so this has no effect.
6. **Figures** (`<campaign>/figures/`): the five W1 example events of v3 (the W1 pair drawn thicker), the three human events of the v3 figures, and two analysed events with at least one D per new dataset (seed 0). CATS ACC has none.
7. **Sensitivity with no time-block split** for the new datasets (X3, X4) is reporting only.
8. **D̂ protocol** under A9 reading 9 is written into `Configs/baselines.toml` (`dip_amended_3`, `dhat_amended_3`, `still_falling_amended_3`) before any D̂ exists.

Sensitivity checks on frozen v4 (report only): `Results/events_v4/sensitivity.md`.

## D̂ start level in the registered v4 replay (added 2 Dec 2026)

The registered v4 replay took the start level of the predicted dip from the recorded speed, while A9 reading 9 puts the simulated speed through the same start window. Both results and the check against the code are in `Docs/deviation_start_level.md`. The simulated start is primary. The Pass 1 verdict is NOT PASSED under both.
