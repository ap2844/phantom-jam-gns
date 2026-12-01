# Implementation audit and decisions

Repository inspected at38a18da, following Person1 handoff. No prior training existed.
Original frozen extraction/scoring/split files are unchanged. Data rebuilt from JRC,
539147 rows/867chunks,59events234 valid D;171/14/49 labels;21testevents84testpairs63/7/14.
HPC first105tests passed. Local later106passed2frozen numerical-hash failures;
the same two failures reproduce on untouched38a18da in the same Windows environment.
Never update golden hashes to suppress this. Primary execution uses the validated HPC stack.

Original task conditioning supersedes the draft independent-network proposal for OUR
model only. Baselines retain independent type fits. These are acceleration models,
not directly trained event classifiers. MSE controls are identical across arms.

Equal-budget repair, after the pilot and during first grid execution: the original
implementation's identical maximum100epochs/patience10 produced different actual
optimization counts. The explicit equal-budget requirement therefore triggers a
repair: all95audit runs execute100epochs, identical minibatch count, paired noise
and sample RNGs. Resume from the saved optimizer/RNG state (independently tested
against uninterrupted training). Best clean-validation checkpoint is primary;
last-epoch sensitivity is saved for every arm. No selection between these analyses
based on test performance. Old early-stopped outputs are preserved under
Results/pilot_early_stopping and are not the final controlled experiment.
This corrects experimental control, does not change any frozen event or pass rule.
Different selected epochs remain possible; first-epoch selections and collisions
must qualify any mechanistic interpretation even if the numerical Pass2 criterion holds.

Five seeds0–4; zero-control reused for mathematically identical eta0arms;
6positivelevels x3arms x5seeds +5controls=95models. Alpha.5partial correction is
preselected exploratory, not test-tuned. Pass2 uses a COMMON registered eta with
>=3matched seeds meeting BOTH corrected and plain conditions, after all95finish.

Baseline source v2.2.0 inspected at commit202a5d4395604b15440837e7a73f841c336c91fa.
Controller views separate human/ACC; min/max separation is registered adaptation.
Training steps are capped at300 (not necessarily300). Rollout loss normalizes gap
and speed squared errors by TRAIN variances. No baseline result is claimed until
its calibration/training/replay actually completes.
