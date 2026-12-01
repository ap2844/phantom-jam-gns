# Publication gap analysis: "Learning the Wrong Stability"

Status: working analysis, 27 Nov 2026. Numbers quoted here come from repository
artifacts; the authoritative current values are in `Results/research_audit/`.
Nothing in this file is a claim of acceptance at any venue.

## 1. What the project actually is

A width-64 monotonic neural car-following model `a = f(s, Δv, v)` with hard sign
constraints `f_s ≥ 0`, `f_Δv ≥ 0`, `f_v ≤ 0`, trained on AstaZero with a GNS-style
procedure: corrupt the *inputs* with a five-step velocity random walk and, in the
"corrected" arm, also subtract the induced acceleration term `α δv/Δt` from the
*target*. Three arms (plain α=0, corrected α=1, partial α=0.5) plus a zero-noise
control are compared at six noise levels. The outcome of interest is not prediction
error but the learned dynamical property: whether growing disturbances are predicted
to grow (`D̂ ≥ 1`) or to decay (`D̂ < 1`).

This is **not** a message-passing graph neural network, and the paper must not imply
that it is. The contribution, if any, is about a *training procedure*, not architecture.

## 2. Established evidence (defensible today)

1. **The trained models are accurate on the registered task.** Zero-noise seeds reach
   Spearman ≈ 0.84 and amplification MAE ≈ 0.053 on 84 held-out AstaZero pairs, with
   zero collisions and complete 60 s rollouts. This is reproducible and already
   evidence that the constrained MLP is a competent acceleration model.
2. **Target correction changes learned dynamics far more than it changes fit.**
   At 3.5 % noise the pilot grid shows corrected false-stability ≈ 30 % versus plain
   ≈ 1.5 %, while gap RMSE is comparable and clean acceleration validation MSE roughly
   doubles (0.060 → 0.134). The effect is present before the model degenerates.
3. **At ≥5 % correction the model fails to optimise.** Pilot diagnostics: corrected
   runs stop at 11 epochs, select epoch 0, validation MSE stays ≈ 0.21 (initialisation
   ≈ 0.223), final-epoch validation MSE rises to 1.23–1.80, and 5 % arms produce
   ≈ 36 non-positive gaps per run. This is optimisation failure plus checkpoint
   selection, not a subtle dynamical effect.
4. **The induced derivative change is not "damping only".** Matched-support comparisons
   (pilot) show corrected − plain changes of roughly `Δf_Δv ≈ +0.33…+0.84`,
   `Δf_s ≈ −0.013…+0.011`, `Δf_v ≈ −0.04…+0.002`, with the equilibrium margin moving
   *up* by ≈ 0.04. The dominant term is relative-velocity sensitivity, not own-speed
   damping. This contradicts a simple "artificial damping" story and is the most
   interesting mechanistic clue.
5. **The IDM+AR(1) rank collapse is not a Monte-Carlo artefact.** With 100 seeds the
   mean-amplification Spearman is 0.148 (vs 0.087 at the registered 20 seeds, and 0.769
   deterministic), with per-pair MC standard error ≈ 0.021 (max 0.041). Seed-resampling
   percentiles for the full budget are [0.065, 0.145, 0.236]; the deterministic value is
   far outside. The nonlinear minimum of stochastic trajectories, not seed noise,
   drives the loss of ranking.

## 3. What is not established

- **Registered Pass 2 has not been established by the preserved artifacts.** The HPC
  runs were early-stopped pilots; the equal-budget repair (100 actual epochs,
  patience disabled) had not executed when the session ended. Any file claiming
  "Pass 2 = true" from those pilots is not the registered result. The equal-budget
  grid was therefore re-run on CPU in this session; the verdict must be read from
  `Results/learned/fixed_budget/pass2.json`, not from the pilot aggregate.
- **Causality is not isolated.** Target correction is confounded with (a) objective
  scale, (b) optimisation failure at high noise, (c) checkpoint selection, (d) reduced
  equilibrium support. Only the 3.5 % regime has zero collisions and non-degenerate
  training, so only there can a dynamical interpretation be defended.
- **The mechanism is not yet identified experimentally.** The population least-squares
  result below predicts a specific bias direction; the derivative decomposition is
  consistent with it, but no experiment yet removes the bias by construction.
- **Generality is untested.** One dataset, one architecture, one noise construction,
  one correction scale α ∈ {0, 0.5, 1}. The 0.5 arm is exploratory and may not be
  presented as a dose-response curve.
- **"Physical fidelity" claims are limited.** `D̂` is an event-level amplification
  estimate from replayed trajectories; it is not a proof of mathematical string
  stability, and the equilibrium-margin analysis only covers bins where a root exists
  in the supported gap band.

## 4. Prior literature overlap (do not claim as novel)

These are established and must be cited, not rediscovered:

- Injection of input noise during training as regularisation, and the general
  errors-in-variables/attenuation literature (noise in inputs biases slopes toward
  zero). The *plain* arm's shrinking `f_Δv` with noise is an instance of attenuation.
- String stability of car-following and ACC platoons, and the distinction between
  linear stability, finite-disturbance amplification and collision-free simulation.
- Empirical/neural car-following models that are accurate in trajectory error yet
  string-unstable, and the general warning that fit quality ≠ dynamical fidelity.
- GNS-style training (Sanchez-Gonzalez et al., ICML 2020) as the source of the
  corrupt-inputs-plus-corrected-target recipe.
- Known failures of learned simulators under rollout (compounding error, distribution
  shift).

The generic sentence "noise in training can make learned dynamics artificially
stable" is therefore **not** a contribution. If it appears in the paper it must be
attributed.

## 5. The narrow, defensible novelty claim

> Under matched input corruption, *target correction* adds a deterministic,
> analytically predictable bias to the learned vector field that is absent when the
> same corruption is applied without correction. This bias is not attenuation, it is
> a rotation of the Jacobian that can move the system across the stability boundary,
> and it can be switched off by decorrelating the correction from the corruption.

Two ingredients make this more than a restatement:

**(a) A closed-form population result.** Let `x̃ = x + δ`, `E[δ]=0`, `δv = e_vᵀδ`,
plain target `y`, corrected target `y − (α/Δt)δv`. For population linear least squares
with the *same* corrupted design in both arms,

```
w_corr − w_plain = −(α/Δt) Σ⁻¹ Cov(x̃, δv),      Σ = Cov(x̃).
```

If `δ ⊥ x`, then `Cov(x̃, δv) = Cov(δ) e_v`, so the bias is
`−(α/Δt) Σ⁻¹ C_δ e_v`: a fixed vector determined by the noise covariance, independent
of the data-generating dynamics. Two consequences follow and are testable:

1. With **clean** inputs (`δ = 0` on the design), correction adds target noise but no
   first-order bias in the population limit.
2. The bias direction is set by `C_δ`, i.e. by the *correlation structure of the
   injected walk* — not simply by "more damping". For the five-step walk used here,
   `δs`, `δΔv` and `δv` are all built from the same increments, so `C_δ e_v` has
   non-zero gap and relative-velocity entries, and `Σ⁻¹` mixes them. This predicts the
   observed dominant `Δf_Δv`, which a pure-damping story does not.

**(b) A nonparametric version.** For unrestricted squared-error regression the
population minimiser is the conditional mean. With jointly Gaussian `(x, δ)`,
`E[δv | x̃] = e_vᵀ C_δ Σ⁻¹ (x̃ − μ)`, hence

```
E[y − (α/Δt)δv | x̃] = E[y | x̃] − (α/Δt) e_vᵀ C_δ Σ⁻¹ (x̃ − μ).
```

The correction adds an exactly *linear* term to the regression function. If the true
`E[y|x]` is linear, this is the same slope shift as (a); if it is nonlinear, it
changes slopes without changing curvature, which is a sharper and more falsifiable
prediction than "the model overfits the noise".

What does **not** survive: with finite data, monotonicity constraints, Adam, and early
stopping, the bias is entangled with optimisation. The high-noise collapse is a clear
example where the "bias" is dominated by failure to fit, so the theory describes the
well-optimised regime (here ≈3.5 %), not the collapsed one.

## 6. The decisive missing control (smallest valuable extension)

The theory says the bias requires the correction to be **correlated with the same
noise that corrupted the inputs**. Therefore add a *sham-correction* arm:

> corrupt inputs with draw `δ`, but subtract `α δ′v/Δt` using an **independent** draw
> `δ′` (same marginal, different seed).

Prediction: sham correction has the same target-noise variance and the same
optimisation difficulty, but `Cov(x̃, δ′v) = 0`, so the first-order slope bias
vanishes and the false-stability rate stays near the plain arm. If that holds, the
mechanism is identified, not merely correlated. If it fails, the paper's causal claim
fails with it — which is exactly why the control is worth running.

This is cheap: one extra arm × 5 seeds × 3 noise levels ≈ 15 small MLP runs, minutes
on CPU. It should be run before any submission.

A second, complementary extension is the existing known-ground-truth C2 study
(linear stable / unstable / near-critical laws with matched arms), which separates
"the estimator does this" from "AstaZero happens to look like this". Together, sham
control + known truth is a credible mechanism paper. Everything else (more datasets,
more architectures, scale-aware correction) is breadth, not necessity.

## 7. Threats a reviewer will raise

| Threat | Current status | Needed |
| --- | --- | --- |
| High-noise "stability" is just collapsed rollouts | Confirmed: ≈36 collisions/run at ≥5 % | Restrict mechanism claims to 3.5 %; report collisions everywhere |
| Checkpoint cherry-picking | Corrected high-noise runs select epoch 0 | Report selected and final epoch separately; show epoch-0 baseline |
| Early stopping ≠ equal budget | Pilots were early-stopped; repair now executed | Report the 100-epoch grid as primary, pilots as historical |
| Equilibrium support differs by arm | 105 vs 140 supported bins | Restrict derivative comparison to matched bins; report support loss |
| Multiple comparisons | 6 levels × 3 arms × 5 seeds | Pre-register the common-η rule (already done); label the rest descriptive |
| α=0.5 is tuned | Preselected, not test-tuned | Keep as exploratory; do not fit a dose-response curve |
| Single dataset | AstaZero only for Pass 2 | Add at least one independent real dataset for a journal |
| No theory-to-experiment link | Population result only | Sham control + known truth |

## 8. What an ICORE A/A* paper would require

Not a longer version of the current report. At minimum:

1. The closed-form bias result with assumptions stated and finite-sample deviations
   measured (not asserted).
2. The sham-correction experiment as the causal linchpin.
3. A known-ground-truth study (stable / near-critical / unstable) showing the bias
   moves the estimated margin in the predicted direction.
4. Matched-budget results with checkpoint-selection effects separated from optimisation
   failure.
5. One independent real dataset for external validity, or an explicit scope statement
   that the claim is about training procedure and demonstrated on one corpus.
6. Pre-registered analysis, released code, pinned environment, and a script that
   regenerates every table from raw artifacts.
7. Honest treatment of the negative/ambiguous results: the effect at high noise is
   partly collapse, and the IDM+AR(1) collapse is an estimator property, not a
   training-procedure effect.

Items 1–4 are achievable with the existing code and CPU-scale compute. Item 5 is the
main resource-dependent gap. No acceptance probability is asserted here; the honest
statement is that the current evidence supports a workshop paper or a strong negative/
methods contribution, and that the sham control is what would make a main-track
submission defensible.

## 9. One-paragraph honest summary

The project has a reproducible, well-instrumented demonstration that correcting
GNS-style target noise changes learned car-following dynamics much more than it
changes fit, and that the change is dominated by relative-velocity sensitivity rather
than simple damping. It also has a clean analytical explanation of why such a bias
must exist and how it scales with `ασ_δv/(Δt)`. What it does not yet have is a
control that isolates the correlation between the correction and the corruption, and
a second real dataset. Without those, the correct claim is "a training procedure can
rotate the learned Jacobian across the stability boundary, and here is the algebra and
one corpus"; with them, it becomes a mechanism paper.
