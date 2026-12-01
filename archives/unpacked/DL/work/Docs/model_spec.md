# Executable model specification (2026-11-27, before training)

Binding protocol: preregistration and amendments 1–3; Configs/baselines.toml.
The extensionless model_spec is preserved as the earlier proposal.

## Decisions and deviations
Original user brief explicitly requests controller conditioning. Our model uses shared
positive matrices and controller-specific biases at every layer, rather than three
independent networks from the draft. Baseline5 retains three independent networks.
This is an implementation decision, not an approved amendment of any frozen rule.
Two tanh layers, width64. Positive weights are softplus(raw), initialized with row
sums near1 to avoid saturation. Biases unconstrained. Physical inputs [s,dv,v] are
normalized by train-only means/SD then sign transformed [+, +, -]. Output is physical
acceleration m/s², no output standardization. Autograd of physical inputs includes
the normalization chain rule. Constraints permit either sign of the margin.

## Training
Five seeds0–4. Adam lr.001, weight_decay explicitly0, batch4096, at most100 epochs,
steps=min(ceil(Ntrain/4096),300), patience10, gradient clip10. Validation is clean
acceleration MSE. Human/max use the baseline-registered train-only 15% time blocks
and60s buffers; test assignments unchanged. Checkpoint selection never uses test.
Controlled audit correction: every arm executes100 actual epochs; patience is
disabled for this experiment only. Preserve best-validation primary and final-epoch
sensitivity checkpoints. See implementation_audit.md for the post-pilot budget repair.
Main controlled audit uses acceleration MSE for every arm including zero noise.
No likelihood-trained control is compared to MSE arms. This MSE-first implementation
does NOT claim to have executed joint likelihood training proposed in earlier drafts.
Optional rollout training uses50 steps,256 segments, error gap/train_gap_variance
+ speed/train_speed_variance, mean over steps and segments, weight1; report whether
enabled. Evaluation health uses60-second windows and event replay extends to each
recorded search end (possibly longer). Baseline5 follows its separate frozen settings
and validation spacing RMSE; any incomplete baseline is reported pending.

## Artificial noise
eta is percentage of frozen ACC-min within-chunk speed SD3.77m/s. Grid
[0,2,3.5,5,7,10,15] percent, seeds0–4. Independent five-step velocity random walks
for leader/follower (increment SD=eta_mps/sqrt5); position error=.1*sum(velocity errors).
Inputs: s+=Pl-Pf, dv+=Vl-Vf, v+=Vf. Targets: a-=alpha*Vf/.1.
plain alpha0, corrected alpha1, partial alpha.5 fixed before results (exploratory,
not tuned on test). Same initialization, sampled indices and noise draws per seed.
Clean zero controls reused transparently. Test replay drift only.

## Residual and likelihood
Separate residual fitting is conditional on trained drift and recorded inputs,
not jointly fitted. xi'=rho*xi+epsilon; sigma denotes STATIONARY acceleration SD;
epsilon SD=sigma*sqrt(1-rho²). Broad rho range[0,.9999] includes .94–.998.
State[v,xi], transition[[1,.1],[0,rho]], speed offset .1*a, process covariance
diag(0,sigma²*(1-rho²)); observation v with SD.02m/s. Initial v=first observation,
Pvv=.02², Pxi=sigma². Score conditional observations t>=1. Measured gap enters
drift as covariate; the speed-only implementation DOES NOT model its .02m error.
A separate conditional TWO-SENSOR likelihood is implemented in joint_residual.py:
state[s,v,xi], A=[[1,-dt,-dt²],[0,1,dt],[0,0,rho]], known forcing
[recorded leader displacement-dt²*a,dt*a,0], Q=diag(0,0,sigma²*(1-rho²)),
H observes first two states, R=diag(.02²,.02²), initialP=diag(Rs,Rv,sigma²).
The supplied a is frozen at recorded states. This is a conditional residual model,
not joint drift optimization or a nonlinear state-feedback likelihood. Independent
dense-Gaussian tests validate its likelihood. Executed fits require actual artifacts;
never interpret fitted residuals as pure driver randomness.

## Integration and scoring
dt=.1; follower speed=max(0,v+.1*a), position+=.1*new_speed. Recorded direct-leader
position is replayed. Count nonpositive gaps but do not clip gaps or drop predictions.
Canonical R2 measurement with recorded foll_search_end and lead_depth; predicted
still-falling trajectories keep their minima. Failures remain explicit.
Primary84 test pairs, no AUROC under small-type rule. Pass1 lower Spearman CI>0
AND beats all five baselines. Missing baselines means Pass1 not established.
Pass2 uses54 growing ACC-min pairs, Dhat<1, registered two conditions in>=3/5seeds.
Equilibrium roots only within train-supported gap/speed bands, sparse bins flagged;
m=.5fv²-fdv*fv-fs is a readout only. Never substitute m for replay Pass2.
