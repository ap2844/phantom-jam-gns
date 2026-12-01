# Independent-review evidence bundle

Generated 2026-11-27T11:02:43.553545+00:00 by `python -m phantomjam.evidence`
from artifacts on disk. No value is hand-entered.

| File | Contents |
| --- | --- |
| `current_status.json` | commit, remote head, run counts, Pass 1/Pass 2 status |
| `run_manifest_index.json` | every fixed-budget and pilot run with manifest/history hashes |
| `registered_pass1.json` | zero-noise five-seed scores and Pass 1 verdict (null if pending) |
| `registered_pass2.json` | equal-budget verdict plus pilot comparison (pilot is not authoritative) |
| `seed_level_metrics.csv` | one row per equal-budget run |
| `noise_arm_summary.csv` | mean/SD by arm and noise level |
| `optimization_diagnostics.csv` | initial/selected/final validation MSE, epoch, gradients, saturation |
| `collision_summary.csv` | non-positive gaps per arm/seed |
| `equilibrium_support_summary.csv` | supported equilibrium bins per arm |
| `derivative_comparison.csv` | matched-support corrected/partial minus plain derivatives |
| `rollout_health_summary.csv` | 60 s window health where computed |
| `ar1_diagnostic_summary.json` | IDM+AR(1) audit, including 100-seed Monte Carlo |
| `secondary_dataset_status.json` | UGA/CARMA/CATS availability, never substituted |
| `test_results.txt` | verbatim pytest output |
| `provenance.json` | generation environment and source roots |

Authoritative Pass 2 source: `Results/runs_fixed_budget` (fixed budget, 100 actual epochs).
`Results/runs` holds preserved early-stopping pilots and is comparison-only.
