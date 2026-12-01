# Viva preparation

**What is predicted?** Acceleration in m/s² from gap, leader-minus-follower speed,
own speed and controller type. The network is not trained to classify events.
Simulating that acceleration against each recorded direct leader gives a follower
speed trajectory; its frozen R2 dip divided by the recorded leader dip gives D_hat.

**What changed since Person1?** Person1 supplied audited data, frozen events,
labels, splits and scoring. Person2 added a monotone controller-conditioned drift,
integration, training/resume, shared replay, five baselines, noise interventions,
conditional stochastic-residual likelihoods, tests, aggregation and real-result figures.
Read Results/learned/summary.md and manifests for what actually finished.

**Why monotone?** The model should accelerate more for a larger gap or a faster
leader, and less at a larger own speed holding the other inputs fixed. Multiplying
normalized own speed by -1 and using nonnegative weights enforces these derivatives.
This does not enforce mathematical string stability: their relative magnitudes
still determine m=.5*f_v²-f_dv*f_v-f_s. Margin is never in the loss.

**Why the noise intervention?** Both noise arms corrupt the same physical inputs
with matched leader/follower random walks. Only target correction differs:
a_target=a_observed-alpha*V_f/.1. Plain alpha0, full alpha1, exploratory partial alpha.5.
Identical data, initializations, optimizer, matched draws and100actualepochs control
other factors. Primary checkpoints follow one clean-validation rule; final-epoch
checkpoints are a predeclared sensitivity after the equal-budget repair.

**What is the suspected mechanism?** Correcting acceleration for injected velocity
error can change the learned acceleration derivatives. We measure all three, look
for supported equilibria and compare finite-event amplification. Neither a positive
margin nor a finite rollout proves the hypothesis or the formation of a traffic jam.
First-epoch checkpoint selection, poor fitting or collisions limit interpretation.

**How is leakage prevented?** Frozen primary test assignments never change.
Normalization and optimization use train only. Human/max validation are reserved
train-time blocks with60sbuffer; ACC-min validates on platoon8. Test events enter
only final metrics and descriptive example selection, never tuning.

**Why Spearman instead of accuracy?** Primary84testpairs include63growing,7dying,
14undecided, with too few dying units for registered AUROC reporting. D is continuous.
Pass1 needs a positive lower Spearman confidence bound and superiority to ALL five
baselines. Event-level bootstrap preserves dependent pairs within an event.

**What is Pass2?** On54empirically growing ACC-min test pairs, false stable means
drift-only D_hat<1. At a common3.5,5or7percent level corrected FSR>.5 and plain at10%
FSR<.2 must both hold in>=3matched seeds. This is a replay criterion, not margin sign.
A completed full grid and explicit limitations are required even for a negative result.

**What does AR(1) mean?** xi_next=rho*xi+epsilon. Sigma here is stationary residual
acceleration SD; innovation SD=sigma*sqrt(1-rho²). Observation-noise-aware Kalman
fits avoid naive lag-one bias. These residuals include model error, sensor effects
and unmodeled driving behavior; they are not pure human randomness. Drift is MSE
trained; separate conditional residual fitting is not joint likelihood drift training.

**Which GPU?** RTX PRO6000 Blackwell MIG48GB, one GPU via courses/course/rtx.
No H200 permission was assigned. Reproduce with Jobs/slurm/research.sh and the
commands in Docs/reproduction.md. Data and large checkpoints stay outside Git.
