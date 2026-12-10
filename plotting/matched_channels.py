"""The matched-channel figure of experiments.marks.matched_channels: integrand effectivity against the feedback
strength, from the three saved results."""
import itertools
from pathlib import Path

from .style import STYLE, save_figure
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np

from experiments.common.results_io import read_json
from experiments.common.rowchecks import CHANNEL_SUM_RTOL, cell_rows, check_squared
from experiments.marks.matched_channels import PAPER


PARTS = ("E_X0", "E_YT", "E_CX", "E_CY")
INTEGRAND_GRID, INTEGRAND_TARGET = 160, 1e-3


def load_checked(results_dir, run):
    """The saved result of one entry of PAPER["runs"], required to be that run's design with every row consistent
    and a positive estimator, so that every effectivity is defined."""
    path = Path(results_dir) / run["result"]
    doc = read_json(path)
    design = {"modes": run["modes"], "targets": run["targets"], "grids": PAPER["grids"],
              "seeds": PAPER["seeds"], "n_paths": PAPER["n_paths"]}
    if any(doc[k] != v for k, v in design.items()) or doc["params"]["beta1"] != run["beta1"]:
        raise ValueError(f"{path}: not the design {design}, beta1={run['beta1']}")
    rows = doc["rows"]
    expected = set(itertools.product(run["modes"], run["targets"], PAPER["grids"], PAPER["seeds"]))
    cell_rows(rows, lambda r: (r.get("mode"), r.get("target_Dpi"), r.get("N"), r.get("seed")), expected, str(path))
    beta = run["beta1"]
    for r in rows:
        cell = f"{path}: cell {(r['mode'], r['target_Dpi'], r['N'], r['seed'])}"
        check_squared({k: r[k] for k in ("Dpi", "Epi", *PARTS)}, cell)
        if r["Epi"] == 0:
            raise ValueError(f"{cell}: Epi = 0, where Dpi / Epi is undefined")
        # The shared channel-sum tolerance, relative only: Epi > 0 here, so no absolute floor is needed.
        if not np.isclose(sum(r[k] for k in PARTS), r["Epi"], rtol=CHANNEL_SUM_RTOL, atol=0):
            raise ValueError(f"{path}: inconsistent component sum")
        if r["mode"] in ("Z", "Uon", "Uoff"):
            if not np.isclose(r["E_CX"], beta ** 2 * r["E_CY"], rtol=1e-10, atol=1e-25):
                raise ValueError(f"{path}: integrand residual identity failed")
    return doc


def load_runs(results_dir):
    """The checked results of the three feedback strengths ({beta1: result}), required to differ only in beta1."""
    docs = {run["beta1"]: load_checked(results_dir, run) for run in PAPER["runs"]}
    base = docs[1.0]
    for doc in docs.values():
        if dict(doc["params"], beta1=1.0) != base["params"]:
            raise ValueError("The feedback sweep must change only beta1")
    return docs


def relative_errors(docs, mode):
    """The signed relative errors 100(r/r_star - 1) in percent of the effectivity r = Dpi/Epi of one mode at the
    plotted grid and target squared error, one row per feedback strength (ascending) and one column per seed."""
    return np.array([[100 * ((r["Dpi"] / r["Epi"]) / (1 / (1 + strength**2)) - 1)
                      for r in docs[strength]["rows"]
                      if r["mode"] == mode and r["N"] == INTEGRAND_GRID and r["target_Dpi"] == INTEGRAND_TARGET]
                     for strength in sorted(docs)])


def plot_matched(docs, figs):
    """Plot the population effectivity and the signed relative errors of the three integrands."""
    strengths = np.array(sorted(docs))
    prediction = 1 / (1 + strengths**2)
    positions = np.arange(len(strengths))
    ticks = [f"{k:.1f}" for k in strengths]
    channels = [
        ("Z", r"$Z$", "o", "#007d72", -0.19),
        ("Uon", r"$U_{\parallel}$", "s", "#a54786", 0.0),
        ("Uoff", r"$U_{\perp}$", "^", "#ae6300", 0.19),
    ]
    style = {
        **STYLE,
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "stix",
        "font.size": 11.5,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#61666b",
        "axes.labelcolor": "#22262a",
        "axes.axisbelow": True,
        "xtick.color": "#343940",
        "ytick.color": "#343940",
        "text.color": "#171b20",
    }
    with plt.rc_context(style):
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(10.2, 3.78), gridspec_kw={"width_ratios": [1, 1.26]}
        )
        fig.subplots_adjust(left=.075, right=.982, bottom=.18, top=.867, wspace=.30)
        for ax in (left, right):
            ax.set_xlabel(r"Feedback coefficient $\kappa_{\rm F}$", labelpad=6)
            ax.tick_params(length=3.5, width=.7)
            ax.grid(axis="y", color="#e2e5e7", linewidth=.65)

        curve = np.linspace(.15, 2.15, 400)
        left.plot(curve, 1 / (1 + curve**2), color="#25292d", lw=1.65)
        left.scatter(strengths, prediction, s=28, color="#25292d", zorder=3)
        for strength, exact in zip(strengths, prediction):
            left.annotate(f"{exact:.3f}", (strength, exact), xytext=(6, 6),
                          textcoords="offset points", fontsize=10.2)
        left.set(xlim=(.1, 2.22), ylim=(.1, 1.05), xticks=strengths,
                 xticklabels=ticks, ylabel="Exact effectivity")
        left.yaxis.set_major_locator(MultipleLocator(.2))

        right.axhline(0, color="#575c60", lw=.95, ls=(0, (4, 3)), zorder=2)
        for mode, label, marker, color, offset in channels:
            errors = relative_errors(docs, mode)
            means = errors.mean(axis=1)
            intervals = np.stack([means - errors.min(axis=1), errors.max(axis=1) - means])
            bars = right.errorbar(
                positions + offset, means, yerr=intervals, fmt=marker, color=color,
                mfc=color, mec="white", mew=.8, ms=7.4, elinewidth=1.6, capsize=4.8, zorder=3,
            )
            for cap in bars.lines[1]:
                cap.set_markeredgewidth(1.6)
            right.plot([], [], marker=marker, ms=6.8, ls="none", color=color, label=label)

        right.set(xlim=(-.45, 2.45), ylim=(-1.5, 1.5), xticks=positions,
                  xticklabels=ticks, ylabel="Relative error (%)")
        right.yaxis.set_major_locator(MultipleLocator(.5))
        right.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))
        right.legend(loc="lower center", bbox_to_anchor=(.5, 1.013), ncol=3,
                     frameon=False, handletextpad=.3, columnspacing=1.1, borderaxespad=0)
        save_figure(fig, figs, "fig_matched_channels.pdf", pad_inches=.13)


def draw(results_dir, figs_dir):
    """Write fig_matched_channels.pdf into ``figs_dir``; return its path."""
    plot_matched(load_runs(results_dir), figs_dir)
    return [Path(figs_dir) / "fig_matched_channels.pdf"]
