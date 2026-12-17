"""Plate diagram of LMrVI: (A) generative process, (B) inference.

Usage (from the project folder):
    python 2_lmrvi/scripts/plot_plate_diagram.py
Writes results/figures/lmrvi_plate_diagram.png and .pdf.
Orange = added by LMrVI; grey/navy = inherited from MrVI.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parents[2] / "results" / "figures"
NAVY, ORANGE, GREY, SHADE = "#2b4c7e", "#d9822b", "#555555", "#d4d4d4"
R = 0.36
plt.rcParams.update({"font.size": 11, "mathtext.fontset": "cm"})


def node(ax, x, y, label, kind="latent", new=False, r=R):
    edge = ORANGE if new else NAVY
    if kind == "param":
        ax.add_patch(FancyBboxPatch((x - r * 0.8, y - r * 0.8), 1.6 * r * 0.8 * 1.0, 1.6 * r * 0.8,
                                    boxstyle="round,pad=0.02", fc="white", ec=edge, lw=1.6))
    else:
        fc = SHADE if kind == "observed" else "white"
        ax.add_patch(Circle((x, y), r, fc=fc, ec=edge, lw=1.8))
        if kind == "det":
            ax.add_patch(Circle((x, y), r * 0.82, fc="none", ec=edge, lw=1.2))
    ax.text(x, y, label, ha="center", va="center", fontsize=13)


def arrow(ax, p, q, new=False, dashed=False, rad=0.0, shrink=R * 72 * 0.62):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13,
                                 color=ORANGE if new else GREY, lw=1.4,
                                 linestyle=(0, (4, 3)) if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=shrink, shrinkB=shrink))


def plate(ax, x0, y0, x1, y1, label, new=False, dashed=False):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=ORANGE if new else "black",
                           lw=1.1, ls="--" if dashed else "-"))
    ax.text(x1 - 0.08, y0 + 0.08, label, ha="right", va="bottom", fontsize=9.5,
            color=ORANGE if new else "black")


def generative(ax):
    ax.set_title("A   Generative process", loc="left", fontsize=13, fontweight="bold")
    # Global plates (outside the cell plate): learned embeddings.
    plate(ax, 0.15, 5.45, 1.75, 6.65, "donors $d$", new=True)
    node(ax, 0.95, 6.05, r"$\alpha_d$", "param", new=True)
    plate(ax, 0.15, 3.05, 1.75, 4.95, "visits $t$", new=True)
    node(ax, 0.95, 4.5, r"$\beta_t$", "param", new=True)
    node(ax, 0.95, 3.7, r"$\tau_t$", "observed", new=True, r=0.3)
    plate(ax, 0.15, 1.55, 1.75, 2.75, "samples $s$", new=True)
    node(ax, 0.95, 2.15, r"$\gamma_s$", "param", new=True)

    plate(ax, 2.2, 0.15, 10.85, 7.15, "cells $n = 1..N$")
    # Index nodes: the donor, visit and sample of cell n.
    for y, lab in ((6.05, "d_n"), (4.15, "t_n"), (2.15, "s_n")):
        node(ax, 3.15, y + 0.62, f"${lab}$", "observed", new=True, r=0.3)
    # Residual effects a, b, c inside a dashed box (each receives u_n).
    ax.add_patch(FancyBboxPatch((4.05, 1.6), 1.1, 5.05, boxstyle="round,pad=0.05",
                                fc="#fdf3e8", ec=ORANGE, lw=1.2, ls="--"))
    ax.text(5.25, 6.55, r"$\varepsilon_n = a_n + b_n + c_n$", ha="left", fontsize=10.5, color=ORANGE)
    for y, lab in ((6.05, "a_n"), (4.15, "b_n"), (2.15, "c_n")):
        node(ax, 4.6, y, f"${lab}$", "det", new=True)
    for (gx, gy), y in (((0.95, 6.05), 6.05), ((0.95, 4.5), 4.15), ((0.95, 2.15), 2.15)):
        arrow(ax, (gx, gy), (4.6, y), new=True, shrink=13)
        arrow(ax, (3.15, y + 0.62), (4.6, y), new=True, shrink=11)
    arrow(ax, (0.95, 3.7), (4.6, 4.15), new=True, shrink=11)

    node(ax, 4.6, 0.8, r"$u_n$")
    arrow(ax, (4.6, 0.75), (4.6, 1.55), shrink=13)
    node(ax, 6.6, 4.15, r"$z_n$", "det")
    arrow(ax, (5.15, 4.15), (6.6, 4.15), new=True, shrink=13)
    arrow(ax, (4.6, 0.75), (6.6, 4.15), rad=0.25)

    plate(ax, 7.75, 2.95, 10.65, 5.4, "genes $g$")
    node(ax, 8.6, 4.15, r"$x_{ng}$", "observed")
    node(ax, 9.9, 4.15, r"$\theta_g$", "param")
    node(ax, 8.6, 6.2, r"$\ell_n$", "observed")
    node(ax, 8.6, 1.65, r"$p_n$", "observed")
    for src in ((6.6, 4.15), (9.9, 4.15), (8.6, 6.2), (8.6, 1.65)):
        arrow(ax, src, (8.6, 4.15))
    notes = [
        (3.2, 0.8, "sample-free\ncell state\n" r"$u_n \sim \mathrm{MoG}$"),
        (6.6, 4.95, "cell state in\nsample $s_n$"),
        (9.65, 6.2, "library\nsize"),
        (9.65, 1.65, "batch\n(10x pool)"),
        (5.45, 6.05, "donor"), (5.45, 4.6, "shared\nvisit"), (5.45, 2.6, "donor ×\nvisit"),
    ]
    for x, y, t in notes:
        ax.text(x, y, t, ha="left" if x > 5.3 and x < 6 else "center", va="center", fontsize=8.5,
                color="#333333")
    ax.set_xlim(0, 11)
    ax.set_ylim(-0.15, 7.25)


def inference(ax):
    ax.set_title("B   Inference (amortized)", loc="left", fontsize=13, fontweight="bold")
    plate(ax, 0.2, 0.15, 6.9, 7.0, "cells $n = 1..N$")
    node(ax, 1.2, 4.9, r"$x_n$", "observed")
    node(ax, 1.2, 2.9, r"$s_n$", "observed")
    node(ax, 3.2, 3.9, r"$u_n$")
    arrow(ax, (1.2, 4.9), (3.2, 3.9), dashed=True)
    arrow(ax, (1.2, 2.9), (3.2, 3.9), dashed=True)
    ax.text(2.05, 5.05, r"$q_\phi(u_n \mid x_n, s_n)$", fontsize=10.5, ha="left")
    ax.add_patch(FancyBboxPatch((4.45, 2.1), 1.0, 3.6, boxstyle="round,pad=0.05",
                                fc="#fdf3e8", ec=ORANGE, lw=1.2, ls="--"))
    for y, lab in ((5.15, "a_n"), (3.9, "b_n"), (2.65, "c_n")):
        node(ax, 4.95, y, f"${lab}$", "det", new=True, r=0.32)
    node(ax, 4.95, 1.0, r"$z_n$", "det")
    arrow(ax, (3.2, 3.9), (4.45, 3.9), new=True, shrink=13)
    arrow(ax, (4.95, 2.1), (4.95, 1.0), new=True, shrink=12)
    arrow(ax, (3.2, 3.9), (4.95, 1.0), rad=0.2)
    ax.text(5.65, 3.9, "same\nnetworks,\nfed the\nsample's\n$d_n, t_n, s_n$", fontsize=8.5, va="center")
    ax.text(3.55, 0.45, r"point estimate (MAP)", fontsize=8.5, ha="center", color="#333333")
    ax.text(3.55, 6.45, "Counterfactual: set $s_n \\to s'$ in the box\nto get the cell in any other sample",
            fontsize=9, ha="center", color="#333333")
    ax.set_xlim(0, 7.1)
    ax.set_ylim(-0.15, 7.25)


EQUATIONS = (
    r"$u_n \sim \sum_k \pi_k\,\mathcal{N}(\mu_k,\sigma_k^2)$" "      "
    r"$a_n = f_a(u_n, \alpha_{d_n})$" "      "
    r"$b_n = f_b(u_n, \beta_{t_n})$,  $b_n = 0$ at baseline (D-1)" "      "
    r"$c_n = f_c(u_n, \gamma_{s_n})$" "\n"
    r"$z_n = W u_n + a_n + b_n + c_n$,  $\varepsilon_n = a_n+b_n+c_n \sim \mathcal{N}(0, I)$" "      "
    r"$x_{ng} \sim \mathrm{NB}\left(\ell_n\, \rho_g(z_n, p_n),\ \theta_g\right)$" "\n"
    r"Continuous time:  linear  $b_n = \tau_{t}\, h(u_n)$;   interpolate  "
    r"$b_n(\tau) = (1-w)\, f_b(u_n, \beta_{t^-}) + w\, f_b(u_n, \beta_{t^+})$,  "
    r"$w = \frac{\tau-\tau_{t^-}}{\tau_{t^+}-\tau_{t^-}}$" "\n"
    r"Objective (minimized):  $-\log p(x_n \mid z_n, p_n) + \mathrm{KL}(q_\phi(u_n)\,\|\,p(u_n))"
    r" - \log \mathcal{N}(\varepsilon_n; 0, I) + \lambda \|c_n\|^2"
    r" + \eta\, \mathrm{mean}_t \frac{\|b(u_n, \beta_{t+1}) - b(u_n, \beta_t)\|^2}{\tau_{t+1} - \tau_t}$"
    r"   (final: $\lambda = 1,\ \eta = 1$)"
)


def main():
    fig = plt.figure(figsize=(16, 8.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[11, 7.1], height_ratios=[7.4, 2.2],
                          hspace=0.05, wspace=0.04)
    a, b, eq = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    generative(a)
    inference(b)
    eq.text(0.5, 0.5, EQUATIONS, ha="center", va="center", fontsize=11.5, linespacing=1.9)
    # Legend.
    eq.text(0.0, -0.22, "Shaded = observed   white circle = latent   double circle = deterministic   "
            "rounded square = learned parameter   $\\tau_t$ = elapsed days   solid = generative   dashed = inference   "
            "orange = added by LMrVI (MrVI has one sample effect $\\varepsilon_n = f(u_n, s_n)$)",
            fontsize=9.5, color="#333333", transform=eq.transAxes)
    for ax in (a, b, eq):
        ax.set_axis_off()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"lmrvi_plate_diagram.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", OUT / "lmrvi_plate_diagram.png")


if __name__ == "__main__":
    main()
