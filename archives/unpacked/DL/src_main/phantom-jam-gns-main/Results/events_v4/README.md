# Results/events_v4: amended analysis (3)

Events v4 under `Docs/prereg_amendment_3.md` (commit `79e9d06`). Everything here is labelled "amended analysis (3)" ("amended (3)" in the deck). v1 (`Results/events/`), v2 (`Results/events_v2/`) and v3 (`Results/events_v3/`) are unchanged and stay reported.

| File | What |
| --- | --- |
| `c9_dip_rule.md` | `Checks/c9_dip_rule.py`: the synthetic check that chose the dip rule (A9: R2), committed before the amendment |
| `floor_check.md`, `floor_check.json` | `Checks/c8_dip_floor.py --datasets`: per-dataset floors at measured noise and sampling rate (A10) |
| `summary.md` | All campaigns and datasets: v1 to v4 side by side, labels per type and setting (all and test), small-type rule per set, W1 check redone, v3 → v4 changes, Makridis comparison v1 to v4 |
| `<campaign>/summary.md`, `summary.json` | One per openACC campaign (astazero, casale, jrc_low_speed, vicolungo, zalazone) and new dataset (uga_ev, cats_acc, carma1): counts, D distributions, search ends, every pair whose label differs from v3 and why |
| `<campaign>/figures/` | AstaZero: the five W1 example events and three human events of v3. New datasets: two random analysed events (seed 0) |
| `deviations.md` | X1 to X6 and the choices made in code |

Rebuild (after the openACC steps in `HANDOFF.md` and the external-data steps in `CLAUDE.md`):

```
python -m phantomjam.events_v4 --all
python -m phantomjam.event_figures_v4 --all
cd Checks && python c9_dip_rule.py --out ../Results/events_v4/c9_dip_rule.md      # ~15 min
python c8_dip_floor.py --datasets uga_ev cats_acc cats_platoon carma1 --out ../Results/events_v4/floor_check.md
```
