"""Draw the diagrams of Docs/equations_and_diagrams.md.

    python Docs/figures/make_figures.py

Drawn from scratch with matplotlib. The gain curves of the margin figure use made-up derivative values;
no figure shows a result.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
INK, SOFT, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#c2521a"
FILL, FILL2, FILL3 = "#eef5fd", "#f4f4f4", "#fdf0e9"


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def box(ax, x, y, w, h, text, fill=FILL, edge=BLUE, size=10, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fill, ec=edge, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, linespacing=1.45)


def arrow(ax, a, b, text="", above=0.12, color=INK, rad=0.0, size=9, dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.3, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle="--" if dashed else "-"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + above, text, ha="center", va="bottom", fontsize=size,
                color=SOFT)


def title(ax, h, text):
    ax.text(0.15, h - 0.28, text, ha="left", va="center", fontsize=12.5, color=INK, fontweight="bold")


def save(fig, name):
    fig.savefig(OUT / name, dpi=170)
    plt.close(fig)


def pipeline():
    w, h = 12, 4.9
    fig, ax = canvas(w, h)
    title(ax, h, "From traffic state to predicted depth ratio (pair mode)")
    y = 2.55
    box(ax, 0.2, y, 1.65, 1.2, "inputs\ngap $s$\n$\\Delta v = v_{lead} - v$\nspeed $v$", FILL2, SOFT)
    box(ax, 2.35, y, 1.75, 1.2, "standardise\n$z = (x-\\mu)/\\sigma$\nthen $z_v \\to -z_v$")
    box(ax, 4.6, y, 1.35, 1.2, "linear\n3 → 64\ntanh")
    box(ax, 6.35, y, 1.35, 1.2, "linear\n64 → 64\ntanh")
    box(ax, 8.1, y, 1.35, 1.2, "linear\n64 → 1")
    box(ax, 9.95, y, 1.85, 1.2, "acceleration\n$a = \\mu(s, \\Delta v, v)$\n(m/s²)", FILL2, SOFT)
    for x0, x1 in ((1.85, 2.35), (4.1, 4.6), (5.95, 6.35), (7.7, 8.1), (9.45, 9.95)):
        arrow(ax, (x0, y + 0.6), (x1, y + 0.6))
    box(ax, 6.6, 0.45, 5.2, 1.15, "semi-implicit Euler, $\\Delta t$ = 0.1 s\n$v' = \\max(0,\\; v + a\\,\\Delta t)$\n"
        "$s' = s + \\Delta x_{lead} - v'\\,\\Delta t$")
    arrow(ax, (10.9, y), (10.9, 1.6))
    arrow(ax, (6.6, 0.95), (1.0, y), rad=-0.13)
    ax.text(3.7, 0.55, "next state; the leader is the recorded car (pair mode)\nor the simulated car ahead (chain mode)",
            ha="center", va="center", fontsize=9, color=SOFT)
    ax.text(0.2, 4.2, "One net per controller type. Registered B5 takes the same three numbers in the order "
            "$(z_s, z_v, -z_{\\Delta v})$.", fontsize=9, color=SOFT)
    ax.text(9.2, 0.15, "$\\hat D$ = simulated dip depth ÷ recorded leader dip depth", ha="center", fontsize=10,
            color=INK)
    save(fig, "pipeline.png")


def loss():
    w, h = 12, 5.1
    fig, ax = canvas(w, h)
    title(ax, h, "Training loss: one-step acceleration error plus rollout error")
    ax.text(0.2, 4.25, "A. One step (batch of 4096 recorded states)", fontsize=10.5, color=INK)
    box(ax, 0.2, 3.1, 2.1, 0.85, "recorded\n$(s, \\Delta v, v)$", FILL2, SOFT)
    box(ax, 3.1, 3.1, 1.5, 0.85, "network $\\mu$")
    box(ax, 5.4, 3.1, 3.2, 0.85, "$L_{acc}$ = mean $(\\mu - a_{rec})^2$", FILL3, ORANGE)
    arrow(ax, (2.3, 3.52), (3.1, 3.52))
    arrow(ax, (4.6, 3.52), (5.4, 3.52))
    ax.text(0.2, 2.45, "B. Rollout (256 segments of 81 samples = 8 s behind the recorded leader)", fontsize=10.5,
            color=INK)
    x0, y0, width = 0.2, 1.35, 8.4
    split = x0 + width * 30 / 80
    box(ax, x0, y0, split - x0 - 0.03, 0.7, "steps 1–30: warm-up\nsimulated, not scored", FILL2, SOFT, 9.5)
    box(ax, split + 0.03, y0, x0 + width - split - 0.03, 0.7,
        "steps 31–80: simulated and scored against the recorded car", FILL, BLUE, 9.5)
    ax.text(x0, y0 - 0.25, "start: recorded speed and position", fontsize=9, color=SOFT)
    ax.text(x0 + width, y0 - 0.25, "gradients flow back through all 80 steps", fontsize=9, color=SOFT, ha="right")
    box(ax, 9.1, 1.1, 2.75, 1.2, "$L_{roll}$ = ½ [ mean $(e_v/\\sigma_v)^2$\n+ mean $(e_s/\\sigma_s)^2$ ]", FILL3,
        ORANGE, 10)
    arrow(ax, (8.6, 1.7), (9.1, 1.7))
    box(ax, 9.1, 3.1, 2.75, 0.85, "$L = L_{acc} + L_{roll}$", FILL3, ORANGE, 12)
    arrow(ax, (8.6, 3.52), (9.1, 3.52))
    arrow(ax, (10.47, 2.3), (10.47, 3.1))
    ax.text(0.2, 0.45, "Adam, gradient norm clipped at 10, 300 steps per epoch, the epoch with the lowest validation "
            "$L$ is kept.", fontsize=9, color=SOFT)
    ax.text(0.2, 0.17, "The stability margin is in no loss. The Pass 2 noise audit uses $L_{acc}$ only.",
            fontsize=9, color=SOFT)
    save(fig, "loss.png")


def monotone():
    w, h = 12, 4.6
    fig, ax = canvas(w, h)
    title(ax, h, "The monotone constraint (main model)")
    ys = (2.85, 1.85, 0.85)
    for y, raw, mid, sign in zip(ys, ("gap $s$", "$\\Delta v$", "speed $v$"), ("$z_s$", "$z_{\\Delta v}$", "$-z_v$"),
                                 ("$\\partial a/\\partial s \\geq 0$", "$\\partial a/\\partial \\Delta v \\geq 0$",
                                  "$\\partial a/\\partial v \\leq 0$")):
        flip = mid.startswith("$-")
        box(ax, 0.2, y, 1.3, 0.65, raw, FILL2, SOFT)
        box(ax, 2.3, y, 1.15, 0.65, mid, FILL3 if flip else FILL, ORANGE if flip else BLUE)
        arrow(ax, (1.5, y + 0.32), (2.3, y + 0.32), "sign flip" if flip else "", color=ORANGE if flip else INK)
        arrow(ax, (3.45, y + 0.32), (4.2, 2.17))
        ax.text(10.65, y + 0.32, sign, fontsize=12, color=INK, ha="center", va="center")
    box(ax, 4.2, 1.35, 4.6, 1.65, "three layers, every weight\n$W = \\mathrm{softplus}(W_{raw}) > 0$\n"
        "(output layer too); biases free\ntanh is increasing")
    box(ax, 9.15, 1.9, 0.5, 0.55, "$a$", FILL2, SOFT, 12)
    arrow(ax, (8.8, 2.17), (9.15, 2.17))
    ax.text(10.65, 3.75, "holds at every input", fontsize=9.5, color=SOFT, ha="center")
    ax.text(0.2, 0.3, "Positive weights through increasing activations make $a$ non-decreasing in each transformed "
            "input; flipping $z_v$ turns that into non-increasing in speed.", fontsize=9, color=SOFT)
    save(fig, "monotone.png")


def vft():
    w, h = 12, 6.0
    fig, ax = canvas(w, h)
    title(ax, h, "V-ft: one copy of the type's net per vehicle, then fine-tuning (post hoc)")
    types = ("human", "ACC-min", "ACC-max")
    vehicles = ("Audi", "BMW", "Mercedes", "Tesla")
    for i, t in enumerate(types):
        y = 3.85 - i * 1.5
        box(ax, 0.2, y, 1.95, 0.95, f"U-roll net\n{t}\n(parent)", FILL2, SOFT, 10)
        for j, v in enumerate(vehicles):
            yy = y + 0.74 - j * 0.34
            box(ax, 5.35, yy, 2.55, 0.28, f"{t} × {v}", FILL, BLUE, 8.5)
            arrow(ax, (2.15, y + 0.47), (5.35, yy + 0.14))
    box(ax, 8.4, 2.05, 3.4, 2.75, "fine-tuning, per copy\n\nrows of that type and vehicle\n$L_{acc} + L_{roll}$\n"
        "learning rate 3·10⁻⁴\nat most 30 epochs, patience 5\nepoch 0 (the unchanged parent)\nis a candidate", FILL3,
        ORANGE, 9.5)
    arrow(ax, (8.4, 3.4), (7.95, 3.4), color=ORANGE)
    ax.text(8.4, 1.35, "Same layers (3-64-64-1, tanh),\ndifferent weights: 12 nets per seed.\n"
            "Input mean and SD stay the parent's\n(type level).", fontsize=9.5, color=INK, va="center")
    ax.text(0.2, 0.2, "U-roll: the same unconstrained 3-64-64-1 net, trained once per controller type on all its "
            "vehicles. Replay picks the net of the follower's type and vehicle.", fontsize=9, color=SOFT)
    save(fig, "vft.png")


def margin():
    fig = plt.figure(figsize=(12, 4.4))
    ax = fig.add_axes((0, 0, 0.5, 1))
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    title(ax, 4.4, "Stability margin at an equilibrium")
    box(ax, 0.2, 2.8, 5.5, 0.75, "equilibrium: $\\mu(s^*,\\, 0,\\, v) = 0$", FILL2, SOFT, 11)
    box(ax, 0.2, 1.75, 5.5, 0.75, "derivatives there: $f_s,\\; f_{\\Delta v},\\; f_v$", FILL2, SOFT, 11)
    box(ax, 0.2, 0.55, 5.5, 0.9, "$m = \\frac{1}{2}f_v^2 - f_{\\Delta v}\\,f_v - f_s$", FILL3, ORANGE, 14)
    arrow(ax, (2.95, 2.8), (2.95, 2.5))
    arrow(ax, (2.95, 1.75), (2.95, 1.45))
    ax.text(0.2, 0.2, "read-out only; never in a loss", fontsize=9, color=SOFT)
    g = fig.add_axes((0.57, 0.14, 0.40, 0.72))
    om = np.linspace(1e-3, 0.9, 600)
    for (fs, fv, fd), color, style, name in (((0.08, -0.07, 0.20), ORANGE, "-", "m < 0"),
                                             ((0.05, -0.60, 0.40), BLUE, "--", "m ≥ 0")):
        m = 0.5 * fv ** 2 - fd * fv - fs
        gain = np.abs((fd * 1j * om + fs) / (-om ** 2 + (fd - fv) * 1j * om + fs))
        g.plot(om, gain, color=color, lw=2, ls=style, label=f"{name}  (m = {m:+.3f} s⁻²)")
        if m < 0:
            g.axvline(np.sqrt(-2 * m), color=color, lw=1, ls=":")
            g.text(np.sqrt(-2 * m) + 0.012, 0.2, "$\\omega = \\sqrt{-2m}$", color=INK, fontsize=9)
    g.axhline(1.0, color="#bbbbbb", lw=1)
    g.set_xlabel("frequency $\\omega$ of the leader's speed wave (rad/s)", fontsize=9, color=SOFT)
    g.set_ylabel("$|G(i\\omega)|$: follower amplitude ÷ leader's", fontsize=9, color=SOFT)
    g.set_title("gain above 1 = the wave grows (made-up derivatives)", fontsize=10, color=INK, loc="left")
    g.tick_params(colors=SOFT, labelsize=9)
    g.set_ylim(0, 1.75)
    g.legend(frameon=False, fontsize=9, loc="upper right")
    for side in ("top", "right"):
        g.spines[side].set_visible(False)
    save(fig, "margin.png")


def pass2():
    w, h = 12, 4.9
    fig, ax = canvas(w, h)
    title(ax, h, "Pass 2: input noise and the corrected acceleration target")
    box(ax, 0.2, 2.9, 2.6, 1.0, "recorded state\n$(s, \\Delta v, v)$\ntarget $a$", FILL2, SOFT)
    box(ax, 4.35, 2.9, 3.35, 1.0, "noisy input\n$(s + \\delta x_L - \\delta x_F,\\;\\; \\Delta v + \\delta v_L - "
        "\\delta v_F,$\n$v + \\delta v_F)$", FILL3, ORANGE, 10)
    box(ax, 8.55, 2.9, 3.25, 1.0, "network $\\mu$\nfitted to $a - \\alpha\\,\\delta v_F / \\Delta t$")
    arrow(ax, (2.8, 3.4), (4.35, 3.4), "add random walk", 0.08)
    arrow(ax, (7.7, 3.4), (8.55, 3.4))
    ax.text(0.2, 2.35, "Why the correction ($\\alpha = 1$): one Euler step from the noisy speed returns the clean next "
            "speed.", fontsize=10.5, color=INK)
    box(ax, 0.2, 0.9, 2.6, 0.9, "noisy speed\n$v + \\delta v_F$", FILL3, ORANGE)
    box(ax, 6.9, 0.9, 4.9, 0.9, "$(v+\\delta v_F) + \\Delta t\\,(a - \\delta v_F/\\Delta t) = v + a\\,\\Delta t$",
        FILL, BLUE, 11)
    arrow(ax, (2.8, 1.35), (6.9, 1.35), "step with the corrected target", 0.08)
    ax.text(0.2, 0.45, "$\\alpha$ = 0 plain, 1 corrected, 0.5 partial. $\\delta v$: sum of 5 Gaussian increments, "
            "SD of the sum = $\\eta$% of 3.77 m/s; $\\delta x$: its integral over those 0.1 s steps.",
            fontsize=9, color=SOFT)
    ax.text(0.2, 0.17, "$L$: leader, $F$: follower, $\\Delta t$ = 0.1 s. Loss: acceleration error only, 100 epochs.",
            fontsize=9, color=SOFT)
    save(fig, "pass2_target.png")


if __name__ == "__main__":
    for f in (pipeline, loss, monotone, vft, margin, pass2):
        f()
    print("figures written to", OUT)
