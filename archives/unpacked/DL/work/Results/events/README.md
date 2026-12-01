# Event extraction results

Produced by `python -m phantomjam.events --campaign astazero` and `python -m phantomjam.event_figures --campaign astazero`, under `Docs/prereg.md` (commit `52e0b57`). Only AstaZero passes the data-quality rules (prereg section 1.2), so it is the only campaign here.

- `astazero/summary.md` and `summary.json`: every count the prereg asks for (section 9), and the comparison with Makridis et al. (2020).
- `astazero/figures/`: six analysed events chosen at random (seed 0).
- `deviations.md`: rules that could not be applied as written, and their consequences. The prereg is unchanged.

The event and pair tables themselves are git-ignored: `Data/processed/astazero/events.parquet` (one row per event × pair), `event_list.parquet` (one row per event, any status) and `candidates.parquet` (every leader slowdown).
