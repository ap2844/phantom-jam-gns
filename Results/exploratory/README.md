# R4 and R5 (EXPLORATORY)

**Definitions proposed 1 Dec 2026, not agreed by the team. Not part of any pass rule.**

## Definitions used, word for word

**R5.** R5 human vs ACC: median measured D per type over all labelled v4 AstaZero pairs (all splits), event-bootstrap 95% intervals, and the difference human minus each ACC type. No model-side R5 (the human margin is not identified; decided 1 Dec).

**R4.** R4 headway ordering: median measured D for ACC-min vs ACC-max with the interval of the difference; plus margin ordering in the speed bins where both types have an equilibrium (main model early, every seed, from margin.py): share of bin x seed cases with m(ACC-min) < m(ACC-max). Also the same margin readout for registered B5, labelled as a readout only.

**closed_loop.** Closed-loop error (EXPLORATORY; definition proposed 1 Dec 2026, not agreed by the team). Non-overlapping 60 s windows from each test chunk of by_run_time_blocks, pair mode, recorded leader, initial gap and speed recorded. Models: B3; B4 (noise on, seeds 0 to 19, its existing AR(1) start rule, mean of the per-seed metrics); registered B5; main model early (noise off; each seed and the mean of per-seed metrics). Metrics per type and pooled: gap RMSE, speed RMSE, share of windows with a collision (gap <= 0), share completed. Intervals by resampling chunks within type, seed 0, 1000 resamples.

## Operational readings (fixed before any result)

See the docstrings of `Src/phantomjam/exploratory_r45.py` (R4, R5) and `Src/phantomjam/closed_loop.py` (closed-loop error). In short: the primary R5/R4 pair set is every v4 AstaZero pair that is scored and has a measured D (dead band included, all splits); the stricter set (grows / dies label at 1.05 only) is a sensitivity. Event bootstrap: 1000 resamples, seed 0, events drawn within vehicle x setting strata per type. A margin case is one (speed bin, seed) in which both ACC-min and ACC-max have an equilibrium in their gap band.

## Files

- `r5_human_vs_acc.csv`: median D per type and human minus each ACC type (both pair sets).
- `r4_headway_ordering_D.csv`: median D of ACC-min and ACC-max and their difference.
- `r4_margin_ordering.json`, `r4_margin_cases_*.csv`, `margin_curves_*.csv`: margin ordering for the main model early (every seed) and, as a readout only, registered B5.
