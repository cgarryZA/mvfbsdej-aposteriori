"""The deep-solver convergence figures of the scored split-sample cohorts: the inventory error and score curves
(fig_deepsolver_lqinventory.pdf) and the LSMC Picard curve (fig_deepsolver_lsmc.pdf)."""
import os

from .style import STYLE, budget_axis, mean_curve, save_figure
import matplotlib.pyplot as plt

from experiments.common.cohorts import COHORTS
from experiments.common.rowchecks import ERROR_FIELDS
from .cohort_rows import checked_rows


def require_components(rows):
    """Refuse inventory rows without the five error components of the figure's right panel. checked_rows has already
    required any row that carries them to carry all five, finite, nonnegative and summing to D_pi."""
    missing = sorted({(r["budget"], r["train_seed"]) for r in rows if not all(k in r for k in ERROR_FIELDS)})
    if missing:
        raise ValueError(f"lqinventory/scores.json: the rows of (budget, seed) cells {missing} carry no error "
                         f"components {ERROR_FIELDS}; rescore the checkpoints to regenerate them")


def plot_lsmc(rows, figs):
    """The Picard convergence curve, preserving the per-budget means and SEs."""
    budgets = sorted({r["budget"] for r in rows})
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.5, 3.1), layout="constrained")
        mean_curve(ax, rows, budgets, "E_pi_plugin",
                   r"$\mathcal{E}_\pi^{\mathrm{plug}}$", "C0", "o-")
        mean_curve(ax, rows, budgets, "D_pi",
                   r"$\mathcal{D}_\pi$", "C3", "s--")
        ax.set_xlabel("Picard iteration")
        ax.set_ylabel("squared error / estimator")
        ax.legend(fontsize=9)
        ax.grid(alpha=.2)
        save_figure(fig, figs, "fig_deepsolver_lsmc.pdf")


def plot_inventory(rows, figs):
    """Total-error and score curves of the scored inventory rows beside the breakdown of D_pi into the error
    components the same rows carry."""
    budgets = sorted({r["budget"] for r in rows})
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True,
                                 layout="constrained")
        fig.get_layout_engine().set(wspace=.10)
        mean_curve(axes[0], rows, budgets, "E_pi_plugin",
                   r"$\mathcal{E}_\pi^{\mathrm{plug}}$", "C0", "o-")
        mean_curve(axes[0], rows, budgets, "D_pi",
                   r"$\mathcal{D}_\pi$", "C3", "s--")
        for part, color, marker in (("X", "#0072B2", "o-"),
                                    ("Y", "#E69F00", "s-"),
                                    ("Z", "#009E73", "^-"),
                                    ("U", "#D55E00", "D-")):
            mean_curve(axes[1], rows, budgets, "D_" + part,
                       rf"$D_{part}$", color, marker)
        for ax in axes:
            budget_axis(ax, budgets)
            ax.grid(alpha=.2)
        axes[0].set_title("(a) Total error and score", fontsize=10)
        axes[1].set_title("(b) Error components", fontsize=10)
        axes[0].set_ylabel("squared error / estimator")
        axes[0].legend(fontsize=9)
        axes[1].legend(fontsize=8, ncol=2)
        save_figure(fig, figs, "fig_deepsolver_lqinventory.pdf")


def draw(results_dir, figs_dir, settings=COHORTS):
    """Write the inventory and LSMC figures of the cohorts in settings (by default the published ones) into
    ``figs_dir``; return their paths. Each cohort must be the complete cohort of its settings."""
    paths = []
    for bench, cohort in settings.items():
        if bench == "lqinventory":
            rows = checked_rows(bench, results_dir, cohort)
            require_components(rows)
            plot_inventory(rows, str(figs_dir))
            paths.append(os.path.join(str(figs_dir), "fig_deepsolver_lqinventory.pdf"))
        elif bench == "lsmc":
            plot_lsmc(checked_rows(bench, results_dir, cohort), str(figs_dir))
            paths.append(os.path.join(str(figs_dir), "fig_deepsolver_lsmc.pdf"))
    return paths
