# Checkpoint:27Nov2026

HPC128tests passed. Frozen data counts reproduced. Source-only changes preserve all frozen rules.

Snapshot:62completed pilot models, including4zero controls. The fixed100epoch audit is still pending; Pass1 and Pass2 are not established.

| Zero seed | Spearman | 95%event CI | D MAE |
| --- | ---: | --- | ---: |
| 0 | 0.8427 | [0.7720, 0.8989] | 0.0533 |
| 1 | 0.8448 | [0.7754, 0.9009] | 0.0533 |
| 2 | 0.8379 | [0.7652, 0.8938] | 0.0532 |
| 3 | 0.8478 | [0.7801, 0.9023] | 0.0517 |

Four registered baselines executed; cf-stabilityMLP is queued. Jobs17834,17837,17838,17839 continue on the authorized own account.
UGA blocked by cluster DNS. Conditional joint residual filters are validated synthetically; real fits remain queued in finalizer.
Read STATE.md and Docs/reproduction.md before resuming.
