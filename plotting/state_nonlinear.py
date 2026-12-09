"""The state-nonlinear figure (fig_state_nonlinear.pdf) of experiments.state_nonlinear.study, from the saved result
and its scored cohort."""
from pathlib import Path

from .style import STYLE, budget_axis, mean_curve, save_figure
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import results_io
from experiments.common.cohort_runs import scores_path
from experiments.state_nonlinear.study import RESULT, join_rows


def load_checked(results_dir):
    """The saved result and its joined scored rows, which need at least two training budgets."""
    path = Path(results_dir) / RESULT
    art = results_io.read_json(scores_path(results_dir, "state_nonlinear"))
    payload = results_io.read_json(path)
    cfg = payload["_config"]
    if len(cfg["budgets"]) < 2:
        raise ValueError(f"{path}: the manuscript compares the final and penultimate training budgets, so it needs "
                         f"at least two budgets, not {cfg['budgets']}")
    return payload, join_rows(payload, art)


def plot_state_nonlinear(rows, budgets, floor, figs):
    """Estimator and full discrete error against training budget on the state-nonlinear benchmark, seed means with
    +-s/sqrt(n) bands, and the martingale floor."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.6, 3.4), layout="constrained")
        mean_curve(ax, rows, budgets, "E_pi_plugin", r"$\mathcal{E}_\pi$", "C0", "o-")
        mean_curve(ax, rows, budgets, "D_pi", r"$\mathcal{D}_\pi$", "C3", "s--")
        ax.axhline(floor, color=".4", lw=.8, ls=":",
                   label=r"$\mathbb{E}|M_N^\pi|^2$")
        budget_axis(ax, budgets)
        ax.set_ylabel("squared error / estimator")
        ax.legend(fontsize=9)
        ax.grid(alpha=.2)
        save_figure(fig, figs, "fig_state_nonlinear.pdf")


def draw(results_dir, figs_dir):
    """Write fig_state_nonlinear.pdf into ``figs_dir``; return its path."""
    payload, rows = load_checked(results_dir)
    cfg = payload["_config"]
    floor = payload["reference"]["martingale_floor_on_scoring_paths"]
    mean_floor = float(np.mean([floor[str(s)] for s in cfg["seeds"]]))
    plot_state_nonlinear(rows, sorted(cfg["budgets"]), mean_floor, figs_dir)
    return [Path(figs_dir) / "fig_state_nonlinear.pdf"]
