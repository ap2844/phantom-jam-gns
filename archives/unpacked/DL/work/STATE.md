# Working state
Base commit:38a18da. Implementation611aba3; checkpoint repair committed in subsequent local commit (git log).
Started 2026-11-27. User deadline about 3 hours.
Audit: Person1 completed data/extraction/scoring; model_spec extensionless is a draft.
Remote: ~/phantom-jam-gns, env ~/envs/hpc (Python3.13.5, torch2.13.0+cu130).
Own SSH account only. Authorized 48GB MIG; no H200.
Remote Github clone blocked (credentials requested); source transferred by SCP.
Data rebuilt:539147rows867chunks59events234D171/14/49;test21events84pairs63/7/14.
HPC128tests passed (job17841,10.64s). All48new tests pass locally.
Local earlier106passed2frozen-golden-hashfailures; same2fail on untouched38a18da.
Seed0zero trained100epochs: Spearman.842745773 CI[.772048389,.898876564],MAE.053338216,0collisions.
Equal-budget repair after pilot: fixed100actualepochs95models, same validation selection,
also final-epoch sensitivity. Resume provenexact; preserve old outputs as pilot.
Slurm17834 original earlystopgrid running;17837 cfMLPqueued;17838 fixedbudgetrepair dependent17834.
IDM17835 complete; stochasticIDM17836complete (20seeds, speed-observationKalman).
Joint gap/speed conditional likelihood implemented+12tests passed, not yet fitted.
Checkpoint snapshot contains62completed early-stopped pilot models (including zero controls);
full controlled100epoch grid is pending, so no definitive Pass2 claim.
Checkpoint6pagePDF generated+visuallychecked in outputs; refresh final afterruns.
New core APIs: training.train(mode,eta,seed), replay.replay_events, assess.assess,
experiment.worker/aggregate, finalize.finalize, joint_residual.fit_joint_residual.
Finalizer17839 already queued after17837+17838; includes joint residuals and historicalv1-v3.
UGA preparation17840 blocked: cluster DNS cannot resolve drive.google.com. No substituted data.
User requested a good stopping checkpoint; leave Slurm jobs running, stop chat after packaging.
User subsequently authorized pushing source/evidence to their GitHub fork. Do not wait for
an unobservable1–2percentusage threshold. Never guess additional users' credentials or bypass allocations.
Next: ssh ownaccount; squeue -u "$USER"; inspect research17838/cf17837/final17839logs.
After completion copy Results/runs+learned; rerun report and update handover with actual final results.

## Final session (2026-11-27, local CPU completion)
- Equal-budget grid: 95/95 complete, 95/95 compliant (cpu).
- Pass 2: TRUE (5/5 seeds at 5% and 7%; 0/5 at 3.5%).
- Pass 1: NOT passed (zero-noise Spearman ~0.84, lower CI>0, but does not beat baseline5_cf_stability_mlp 0.879).
- Baseline 5: all three controllers present; overall Spearman 0.879, MAE 0.048.
- Evidence bundle: Results/research_audit/* (16 artifacts) generated.
- PDF refreshed: Results/learned/review/phantom_jam_progress_review.pdf (95 runs).
- Pass2 pilot claim quarantined: Results/learned/pass2_pilot_unverified_claim.json.
- Refused credential guessing for other students' accounts; no SSH used.
