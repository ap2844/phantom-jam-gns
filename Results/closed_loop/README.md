# Closed-loop error (EXPLORATORY)

**Definition proposed 1 Dec 2026, not agreed by the team. Not part of any pass rule.**

Definition, word for word:

> Closed-loop error (EXPLORATORY; definition proposed 1 Dec 2026, not agreed by the team). Non-overlapping 60 s windows from each test chunk of by_run_time_blocks, pair mode, recorded leader, initial gap and speed recorded. Models: B3; B4 (noise on, seeds 0 to 19, its existing AR(1) start rule, mean of the per-seed metrics); registered B5; main model early (noise off; each seed and the mean of per-seed metrics). Metrics per type and pooled: gap RMSE, speed RMSE, share of windows with a collision (gap <= 0), share completed. Intervals by resampling chunks within type, seed 0, 1000 resamples.

Operational reading: see the docstring of `Src/phantomjam/closed_loop.py` (fixed before any result).

Files: `closed_loop_summary.csv` (per model and seed rule, per type and pooled, with 95% chunk-resampled intervals), `closed_loop_windows.csv` (every window, model and seed), `closed_loop_info.json` (window and chunk counts).

Windows per type: {'human': 78, 'ACC-min': 191, 'ACC-max': 20}; chunks per type: {'human': 78, 'ACC-min': 191, 'ACC-max': 20}.
