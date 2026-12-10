"""Shared drawing helpers of the figure modules: the common style, the budget axis, the seed-mean curve and the
PDF writer."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STYLE = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False}
BUDGET_TICKS = [0, 25, 100, 400, 1600, 3200]


def save_figure(fig, figs, name, tight=True, pad_inches=.06):
    """Write a vector PDF with Type 42 fonts and without a variable creation timestamp, atomically, and close the
    figure; tight crops it to its drawn content, otherwise the figure keeps its own canvas."""
    figs = Path(figs)
    figs.mkdir(parents=True, exist_ok=True)
    target = figs / name
    temporary = target.with_suffix(".tmp.pdf")
    crop = dict(bbox_inches="tight", pad_inches=pad_inches) if tight else {}
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(temporary, metadata={"CreationDate": None}, **crop)
    temporary.replace(target)
    plt.close(fig)


def budget_axis(ax, budgets):
    """Show the actual zero budget, linear through the first positive budget."""
    positive = [b for b in budgets if b > 0]
    threshold = min(positive)
    ax.set_xscale("symlog", linthresh=threshold, linscale=.6)
    ax.set_xlim(-.04 * threshold, max(budgets) * 1.1)
    ticks = [b for b in BUDGET_TICKS if b in budgets]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(b) for b in ticks], fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("training budget $K$")


def budget_mean_se(rows, buds, field):
    """Per-budget seed mean and standard error (ddof=1, 0 for a single seed) of row[field], aligned with buds."""
    means, ses = [], []
    for b in buds:
        v = np.array([r[field] for r in rows if r["budget"] == b], float)
        means.append(float(v.mean()))
        ses.append(float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)
    return means, ses


def mean_curve(ax, rows, budgets, field, label, color, marker):
    """Seed mean of row[field] against budget with its standard-error band, on a log axis."""
    mean, se = map(np.asarray, budget_mean_se(rows, budgets, field))
    ax.fill_between(budgets, np.maximum(mean - se, 1e-300), mean + se,
                    color=color, alpha=.18, lw=0)
    ax.plot(budgets, mean, marker, color=color, ms=3.8, lw=1.2, label=label)
    ax.set_yscale("log")
