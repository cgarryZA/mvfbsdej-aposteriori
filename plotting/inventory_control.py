"""The interacting inventory control figure (fig_inventory_control.pdf) of experiments.lqinventory.control, from
the saved result."""
from pathlib import Path

from .style import BUDGET_TICKS, STYLE, budget_axis, mean_curve, save_figure
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import results_io
from experiments.common.rowchecks import cell_rows, check_checkpoint_ids, cohort_grid
from experiments.lqinventory.control import PAPER, RESULT


def check_cells(payload, path):
    """Raise unless the saved cells are exactly one per (budget, seed) of the recorded design, each on its own
    checkpoint."""
    cfg = payload["_config"]
    want = set(cohort_grid(cfg["seeds"], cfg["budgets"], str(path)))
    check_checkpoint_ids(payload["cells"], f"{path}: cells")
    cell_rows(payload["cells"], lambda c: (c.get("budget"), c.get("train_seed")), want, f"{path}: cells (budget, seed)")


def load_checked(results_dir):
    """The saved result, required to hold the paper cohort's cells."""
    path = Path(results_dir) / RESULT
    payload = results_io.read_json(path)
    cfg = payload["_config"]
    if (cfg["seeds"], cfg["budgets"]) != (PAPER["seeds"], PAPER["budgets"]):
        raise ValueError(f"{path}: seeds {cfg['seeds']} and budgets {cfg['budgets']} are not the paper cohort")
    check_cells(payload, path)
    return payload


def plot_inventory_control(payload, figs):
    """Interacting inventory control: (a) regret against the estimator for every checkpoint, with the baseline B and
    the upper bound of the regret proposition; (b) seed means of estimator, error and regret against training budget."""
    cells = payload["cells"]
    budgets = payload["_config"]["budgets"]
    B, C = payload["B"], payload["constants"]["C_inv"]
    E = np.array([c["A"]["E"] for c in cells])
    R = np.array([c["A"]["regret"] for c in cells])
    K = np.array([c["budget"] for c in cells], float)
    norm = matplotlib.colors.Normalize(0, np.log1p(K.max()))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "viridis_dark", plt.get_cmap("viridis")(np.linspace(0, .8, 256)))
    rows = [dict(budget=c["budget"], E=c["A"]["E"], D=c["A"]["D"], R=c["A"]["regret"]) for c in cells]
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(8.8, 3.5), layout="constrained")
        e = np.geomspace(E.min() / 1.6, E.max() * 1.6, 200)
        a.plot(e, (np.sqrt(C * e) + np.sqrt(B)) ** 2, color=".25", lw=1.0, label="upper bound")
        a.axhline(B, color=".25", lw=.9, ls="--", label=r"Euler feedback regret ($B_{\pi,p}$)")
        sc = a.scatter(E, R, c=np.log1p(K), cmap=cmap, norm=norm, s=15, edgecolors="k", linewidths=.3, zorder=3)
        a.set(xscale="log", yscale="log", xlabel=r"$\mathcal{E}_{\pi,p}$", ylabel=r"regret $\mathcal{R}_{\pi,p}$")
        a.set_title("(a) Regret against the estimator", fontsize=9)
        a.legend(fontsize=8, loc="upper left")
        a.grid(alpha=.2)
        cb = fig.colorbar(sc, ax=a, pad=.01)
        cb.set_ticks(np.log1p(BUDGET_TICKS))
        cb.set_ticklabels([str(t) for t in BUDGET_TICKS])
        cb.ax.tick_params(labelsize=8)
        cb.ax.set_title("$K$", fontsize=9)
        mean_curve(b, rows, budgets, "E", r"$\mathcal{E}_{\pi,p}$", "C0", "o-")
        mean_curve(b, rows, budgets, "D", r"$\mathcal{D}_{\pi,p}$", "C3", "s--")
        mean_curve(b, rows, budgets, "R", r"$\mathcal{R}_{\pi,p}$", "C2", "^-")
        b.axhline(B, color=".25", lw=.9, ls="--", label=r"Euler feedback regret ($B_{\pi,p}$)")
        budget_axis(b, budgets)
        b.set_title("(b) Seed means over training", fontsize=9)
        b.set_ylabel("estimator, error, regret")
        b.legend(fontsize=8)
        b.grid(alpha=.2)
        save_figure(fig, figs, "fig_inventory_control.pdf")


def draw(results_dir, figs_dir):
    """Write fig_inventory_control.pdf into ``figs_dir``; return its path."""
    plot_inventory_control(load_checked(results_dir), figs_dir)
    return [Path(figs_dir) / "fig_inventory_control.pdf"]
