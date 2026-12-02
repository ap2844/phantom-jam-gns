# Equations and diagrams

Notation: s gap (m), v follower speed, v_lead leader speed, **Δv = v_lead − v**, Δt = 0.1 s. All diagrams are drawn by `Docs/figures/make_figures.py`. Each equation below names the code it describes; the forward passes, both rollout losses, the monotone signs, the V-ft inheritance, the margin and the Pass 2 target were also checked numerically against the code and the stored weights.

Models under `Extensions/` (U-roll, V-ft, Pass 2) are post hoc.

## 1. From state to predicted depth ratio

![Pipeline](figures/pipeline.png)

Inputs x = (s, Δv, v) are standardised with the training mean μ and standard deviation σ of the controller type, and the speed entry changes sign: z = (z_s, z_Δv, −z_v).

$$h_1=\tanh(W_1 z+b_1),\qquad h_2=\tanh(W_2 h_1+b_2),\qquad a=W_3 h_2+b_3$$

with sizes 3 → 64 → 64 → 1.

| Model | Input vector | Weights | Code |
| --- | --- | --- | --- |
| main model | (z_s, z_Δv, −z_v) | positive (section 3) | `Src/phantomjam/monotone_mlp.py` |
| U-roll, U-ft, V-ft | (z_s, z_Δv, −z_v) | unconstrained | `Extensions/Src/phantomjam/stage1/nets.py` (`AccNet.transform`, `forward`) |
| registered B5 | (z_s, z_v, −z_Δv) | unconstrained | `Src/phantomjam/unconstrained_mlp.py` |

Replay is semi-implicit Euler with the speed clipped at 0 (`Src/phantomjam/idm_replay.py`, `simulate_pair`; `version_replay.py`, `simulate_on_grid`; `chain.py`, `simulate`):

$$v_{k+1}=\max(0,\;v_k+a_k\,\Delta t),\qquad s_{k+1}=s_k+\Delta x_{lead,k}-v_{k+1}\,\Delta t$$

where Δx_lead is the distance the car ahead travels in the step: from the recorded positions in pair mode, Δt × (its speed after the step) in chain mode. The predicted depth ratio is D̂ = (start level − lowest simulated speed from the leader's fall to the end of the search) ÷ the recorded leader's dip depth (`Src/phantomjam/dip_rules.py`, rule R2; for the start level see `Docs/deviation_start_level.md`).

## 2. Training loss: one step plus rollout

![Loss](figures/loss.png)

$$L_{acc}=\frac1N\sum_{i=1}^{N}\big(\mu(x_i)-a_i\big)^2,\qquad N=4096$$

For the rollout, 256 segments of 81 samples are drawn. Each follower starts at its recorded speed and position and is simulated for 80 steps behind the recorded leader. With the first 30 steps left unscored:

$$L_{roll}=\frac12\Big[\operatorname{mean}_{k>30}\Big(\frac{v_k-v^{rec}_k}{\sigma_v}\Big)^2+\operatorname{mean}_{k>30}\Big(\frac{s_k-s^{rec}_k}{\sigma_s}\Big)^2\Big],\qquad L=L_{acc}+L_{roll}$$

Gradients pass back through the whole simulation. Code: `Src/phantomjam/train.py` (`acceleration_loss`, `rollout_loss`, `train_one_model`) for the main model and registered B5; `Extensions/Src/phantomjam/stage1/losses.py` for U-roll and its descendants. The stability margin is not in any loss.

## 3. The monotone constraint

![Monotone](figures/monotone.png)

Every weight matrix is W = softplus(W_raw) = log(1 + e^{W_raw}) > 0; biases are free (`Src/phantomjam/monotone_mlp.py`, `PositiveLinear`). Because tanh is increasing, the output is non-decreasing in every entry of z. With z = (z_s, z_Δv, −z_v) this gives, at every input,

$$\frac{\partial a}{\partial s}\ge 0,\qquad\frac{\partial a}{\partial \Delta v}\ge 0,\qquad\frac{\partial a}{\partial v}\le 0$$

No past accelerations enter the network.

## 4. V-ft

![V-ft](figures/vft.png)

1. **U-roll:** one unconstrained net per controller type (human, ACC-min, ACC-max), trained with L from section 2 (learning rate 10⁻³, at most 100 epochs, patience 10).
2. **V-ft:** for every controller type × follower vehicle, a copy of that type's U-roll net of the same seed is trained further on that vehicle's rows only: L_acc + L_roll, learning rate 3·10⁻⁴, at most 30 epochs, patience 5, 300 steps per epoch. The unchanged parent counts as epoch 0 and is kept if no later epoch has a lower validation loss. The input mean and standard deviation stay the parent's.

The layers are the same and the weights differ: 12 nets per seed, 5 seeds. Code and config: `Extensions/Src/phantomjam/stage6/train.py` (`train_mlp`, `fit_slot`), `Extensions/Configs/stage6/candidates.toml`. U-ft is the same fine-tuning without the vehicle split (`stage7`).

## 5. Stability margin

![Margin](figures/margin.png)

At an equilibrium μ(s*, 0, v) = 0 let f_s, f_Δv, f_v be the derivatives of the acceleration. A small speed wave of the leader at frequency ω reaches the follower with gain

$$|G(i\omega)|=\left|\frac{f_{\Delta v}\,i\omega+f_s}{-\omega^2+(f_{\Delta v}-f_v)\,i\omega+f_s}\right|$$

and, squaring and rearranging, |G| ≤ 1 holds exactly when ω² + 2m ≥ 0, with

$$m=\tfrac12 f_v^2-f_{\Delta v}\,f_v-f_s$$

So for m ≥ 0 no frequency is amplified, and for m < 0 the frequencies 0 < ω < √(−2m) are. This is the continuous-time, delay-free linearisation around a stable equilibrium; it says nothing exact about a finite dip. Code: `Src/phantomjam/margin.py` (`margin`, `transfer_gain`). Stored values: `Results/submission/margins.md`. The gain curves in the figure use made-up derivatives.

## 6. Pass 2: input noise and the corrected target

![Pass 2 target](figures/pass2_target.png)

For each training row, independent random walks of 5 steps are drawn for the follower (F) and the leader (L). δv is the walk's last value (standard deviation η% of 3.77 m/s) and δx its integral with 0.1 s steps. Then

$$\tilde x=\big(s+\delta x_L-\delta x_F,\;\;\Delta v+\delta v_L-\delta v_F,\;\;v+\delta v_F\big),\qquad \tilde a=a-\alpha\,\frac{\delta v_F}{\Delta t}$$

with α = 0 (plain), 1 (corrected) or 0.5 (partial). With α = 1, one Euler step from the noisy speed gives (v + δv_F) + Δt·ã = v + a·Δt, the clean next speed. This is the idea of the training noise correction in graph network simulators, applied to this state.

The Pass 2 network is a monotone 3-64-64-1 net too, but not the main model: its weights are shared by the three controller types and each type has its own biases, inputs are standardised over all types together, the loss is the acceleration error only, and every run lasts 100 epochs, selected on clean validation error. Code: `Extensions/Src/phantomjam/models.py` (`random_walk_noise`, `corrupt_inputs`, `MonotonicDrift`), `training.py`, `fixed_budget.py`; `Extensions/Configs/training.toml`. Results and their limits: `Results/submission/table.md`, backup table 5.
