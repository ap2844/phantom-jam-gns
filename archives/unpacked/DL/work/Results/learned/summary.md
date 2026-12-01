# Person2 executed results - amended analysis (3)

| Seed | Spearman | 95% whole-event interval | D MAE | Pass1 |
| --- | ---: | --- | ---: | --- |
| 0 | 0.8435 | [0.7726, 0.9003] | 0.0541 | False |
| 1 | 0.8441 | [0.7741, 0.9016] | 0.0534 | False |
| 2 | 0.8393 | [0.7664, 0.8960] | 0.0525 | False |
| 3 | 0.8496 | [0.7823, 0.9034] | 0.0521 | False |
| 4 | 0.8381 | [0.7668, 0.8942] | 0.0537 | False |

Spearman across seeds: mean 0.8429, SD 0.0045.
Equal-budget audit: 95/95 models; primary Pass2=True; fixed-final sensitivity=True.

Primary metrics include all84frozen pairs. No primary AUROC is reported. Pass2 population54growingACC-min pairs.
First-epoch validation selection, model mismatch, absent equilibria and non-positive gaps limit mechanistic conclusions.
Conditional AR(1) fits are separate from MSE drift training; no joint likelihood-trained drift is claimed.

Evidence: Results/runs/*/manifest.json, history.json, evaluation; Results/learned/pass1.json and pass2.json.
Final-epoch analyses are supplementary and cannot replace the primary selection rule.
