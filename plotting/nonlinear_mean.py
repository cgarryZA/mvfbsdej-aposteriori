"""The paired nonlinear-mean figure (fig_nonlinear_mean.pdf) of experiments.nonlinear_mean, from the two scored
cohorts."""
from pathlib import Path

from .style import STYLE, budget_axis, mean_curve, save_figure
import matplotlib.pyplot as plt

from experiments.common import results_io
from experiments.common.cohort_runs import scores_path
from experiments.common.rowchecks import check_split_artifact
from experiments.nonlinear_mean import PAPER


def load_cohorts(results_dir):
    """The scored rows of each law strength ({strength: rows}), each the complete cohort of its settings, on the
    checkpoint of its own cohort, budget and seed."""
    cohorts = {}
    for strength in PAPER["strengths"]:
        path = scores_path(results_dir, f"nonlinear_mean_{strength}")
        art = results_io.read_json(path)
        check_split_artifact(art, PAPER["budgets"], PAPER["seeds"], PAPER["B_A"], PAPER["B_B"], where=path,
                             benchmark=f"nonlinear_mean_{strength}")
        cohorts[strength] = art["rows"]
    return cohorts


def plot_nonlinear(cohorts, budgets, figs):
    """Paired nonlinear-law runs ({law strength: scored rows}) with common vertical limits and the actual K=0."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True,
                                 layout="constrained")
        for strength, ax in enumerate(axes):
            rows = cohorts[strength]
            mean_curve(ax, rows, budgets, "E_pi_plugin",
                       r"$\mathcal{E}_\pi^{\mathrm{plug}}$", "C0", "o-")
            mean_curve(ax, rows, budgets, "D_pi",
                       r"$\mathcal{D}_\pi$", "C3", "s--")
            budget_axis(ax, budgets)
            ax.set_title(rf"({chr(97 + strength)}) $\lambda={strength}$", fontsize=11)
            ax.legend(fontsize=9)
            ax.grid(alpha=.2)
        axes[0].set_ylabel("squared error / estimator")
        save_figure(fig, figs, "fig_nonlinear_mean.pdf")


def draw(results_dir, figs_dir):
    """Write fig_nonlinear_mean.pdf into ``figs_dir``; return its path."""
    plot_nonlinear(load_cohorts(results_dir), PAPER["budgets"], figs_dir)
    return [Path(figs_dir) / "fig_nonlinear_mean.pdf"]
