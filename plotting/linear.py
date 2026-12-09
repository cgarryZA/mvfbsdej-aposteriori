"""The figures of the linear benchmark: effectivity under grid refinement (fig_twosided_grid.pdf) and the
continuous-time error and remainder comparison (fig_tau_continuous.pdf).

``draw(results_dir, figs_dir)`` reads linear/discrete/base.json, linear/continuous/main.json and
linear/continuous/exact.json from ``results_dir``. Every input must be present and complete, and the sweep and the
simulated continuous-time comparison must have a PASS verdict; a sweep's verdict and bands are those of its rows
(``experiments.linear.discrete.summarise``).
"""
import os

from .style import STYLE, save_figure
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import results_io
from experiments.linear import discrete
from experiments.linear.continuous import protocol, simulated as simulated_study

BASE = "linear/discrete/base.json"
CONTINUOUS = "linear/continuous/main.json"
POPULATION = "linear/continuous/exact.json"


def require_pass(v, name, label):
    """Raise RuntimeError unless the verdict v of the saved result name starts with PASS."""
    if not (isinstance(v, str) and v.startswith("PASS")):
        raise RuntimeError(f"non-canonical source: {name} (used for {label}) "
                           f"verdict={v!r} does not start with 'PASS'")


def load_source(results_dir, name, label):
    """The saved result ``name`` under ``results_dir``, required present and with a verdict starting PASS."""
    doc = results_io.read_json(os.path.join(results_dir, name))
    require_pass(doc.get("summary", {}).get("verdict"), name, label)
    return doc


def load_sweep(results_dir, name, label):
    """The saved validation sweep ``name``, its cells (``sweep_cells``) and the summary of its rows over its
    design grids, required present, complete, recorded with the seed of its design run and with a verdict starting
    PASS."""
    doc = results_io.read_json(os.path.join(results_dir, name))
    run = discrete.PAPER["runs"][name]
    seed = doc.get("seed")
    if isinstance(seed, bool) or seed != run["seed"]:
        observed = "no seed" if "seed" not in doc else f"seed {seed!r}"
        raise ValueError(f"{name}: records {observed}, expected seed {run['seed']}")
    cells = sweep_cells(doc, name)
    s = discrete.summarise(doc["rows"], run["grids"], oracle_law=not run.get("particle_law", False))
    require_pass(s["verdict"], name, label)
    return doc, cells, s


def require_keys(doc, keys, where):
    """Raise RuntimeError when any of keys is absent from doc."""
    missing = [k for k in keys if k not in doc]
    if missing:
        raise RuntimeError(f"{where}: missing required JSON keys {missing}")


def check_continuous_design(simulated):
    """Raise unless the continuous-time comparison has the paper's grids, regimes, targets, path counts and reference level."""
    grids = simulated_study.PAPER["coarse"]
    run = simulated_study.PAPER["runs"]["linear/continuous/main.json"]
    if sorted(r["N"] for r in simulated["rows"]) != sorted(grids):
        raise ValueError(f"linear/continuous/main.json: rows cover grids {sorted(r['N'] for r in simulated['rows'])}, "
                         f"not {sorted(grids)}")
    got = sorted((r["regime"], r["N"]) for r in simulated["regimes"])
    want = sorted((name, N) for name, _ in protocol.TARGETS for N in grids)
    if got != want:
        raise ValueError(f"linear/continuous/main.json: regime cells {got} are not the regime/grid product {want}")
    if continuous_targets(simulated) != dict(protocol.TARGETS):
        raise ValueError(f"linear/continuous/main.json: regime targets {continuous_targets(simulated)} are not "
                         f"{dict(protocol.TARGETS)}")
    if ((simulated["n_paths"], simulated["n_calibration_paths"], simulated["m_fine"])
            != (run["n_paths"], run["n_calibration_paths"], run["m_fine"])):
        raise ValueError("linear/continuous/main.json: unexpected calibration/scoring counts or reference level")


def load_continuous(results_dir):
    """The simulated continuous-time comparison and the exact population input, each with its required keys, the
    simulated one with a PASS verdict and the paper's design."""
    simulated = load_source(results_dir, CONTINUOUS, "thm:cont simulation")
    population = results_io.read_json(os.path.join(results_dir, POPULATION))
    require_keys(simulated, ["regimes", "m_fine", "n_paths"], CONTINUOUS)
    check_continuous_design(simulated)
    require_keys(population, ["rows"], POPULATION)
    return simulated, population


def sweep_cells(doc, name):
    """The rows of the saved sweep name keyed by (mode, eps, N), required to cover its PAPER design exactly once
    with a finite D_pi/E_pi in every cell."""
    design = discrete.PAPER
    want = {(m, e, N) for m in design["modes"] for e in design["eps"] for N in design["runs"][name]["grids"]}
    cells = {}
    for r in doc["rows"]:
        key = (r["mode"], r["eps"], r["N"])
        if key in cells:
            raise ValueError(f"{name}: duplicate cell (mode, eps, N) = {key}")
        e, d = r.get("Epi"), r.get("Dpi")
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in (e, d))
        try:
            finite = numbers and np.isfinite(discrete.effectivity(r))
        except ValueError as err:
            raise ValueError(f"{name}: {err}") from err
        if not finite:
            raise ValueError(f"{name}: cell {key} has no finite ratio Dpi/Epi (Epi={e!r}, Dpi={d!r})")
        cells[key] = r
    missing, extra = sorted(want - set(cells)), sorted(set(cells) - want)
    if missing or extra:
        raise ValueError(f"{name}: cells do not match the study design "
                         f"(missing {missing[:5]}, unexpected {extra[:5]})")
    return cells


def grid_effectivity(ax, rows, modes, cmin, cmax, title):
    """Mean effectivity of each perturbation mode against the grid, over the measured band."""
    Ns = sorted({r["N"] for r in rows})
    for m in modes:
        ys = [float(np.mean([discrete.effectivity(r) for r in rows if r["mode"] == m and r["N"] == N])) for N in Ns]
        ax.semilogx(Ns, ys, "o-", ms=4, lw=1, label=m)
    ax.axhspan(cmin, cmax, color="0.85", zorder=0)
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(N) for N in Ns])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"time steps $N$ (grid)")
    ax.set_ylabel(r"$\mathcal{D}_\pi/\mathcal{E}_\pi$")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2, loc="upper right")


def draw_twosided_grid(rows, cmin, cmax, figs_dir):
    """Draw fig_twosided_grid.pdf: the effectivity of the checked validation rows under grid refinement, against
    their band [cmin, cmax].

    Returns:
        The written path.
    """
    modes = sorted({r["mode"] for r in rows})
    fig, one = plt.subplots(figsize=(4.4, 3.5))
    grid_effectivity(one, rows, modes, cmin, cmax,
                     "effectivity under grid refinement")
    fig.tight_layout()
    save_figure(fig, figs_dir, "fig_twosided_grid.pdf", tight=False)
    return os.path.join(figs_dir, "fig_twosided_grid.pdf")


def check_continuous_population(payload, population):
    """Reject an exact population input that does not belong to the simulated continuous-time payload."""
    if population.get("params") != payload.get("params"):
        raise ValueError("The population and simulated inputs use different parameters")
    grids = sorted(payload["coarse"])
    rows = population["rows"]
    if sorted(r["N"] for r in rows) != grids or len(rows) != len(grids):
        raise ValueError("The population input must have one row for each simulated coarse grid")
    T = population["params"]["T"]
    for r in rows:
        values = [r[k] for k in ("tau", "Dc_population", "R_population", "Dc_over_R_population",
                                 "max_cell_xy_error", "terminal_xy_error")]
        if not np.isfinite(values).all() or min(r["tau"], r["Dc_population"], r["R_population"]) <= 0:
            raise ValueError(f"Population row N={r['N']} must be finite with positive error and remainder")
        if not np.isclose(r["tau"], T / r["N"], rtol=1e-14, atol=0):
            raise ValueError(f"Population row N={r['N']} does not have tau = T/N")
        if not np.isclose(r["Dc_over_R_population"], r["Dc_population"] / r["R_population"],
                          rtol=1e-13, atol=0):
            raise ValueError(f"Population row N={r['N']}: the ratio is not error/remainder")
        if not np.isclose(r["Dc_population"], r["max_cell_xy_error"] + r["terminal_xy_error"],
                          rtol=1e-13, atol=0):
            raise ValueError(f"Population row N={r['N']}: the error is not its cell maximum plus terminal part")


def continuous_targets(payload):
    """Nominal targets of the simulated regimes, from their recorded target_ratio fields."""
    targets = {}
    for r in payload["regimes"]:
        if targets.setdefault(r["regime"], r["target_ratio"]) != r["target_ratio"]:
            raise ValueError(f"Regime {r['regime']} mixes nominal targets")
    if sorted(targets.values()) != sorted(payload["targets"]) or min(targets.values()) != 0:
        raise ValueError("The simulated regimes must be the unperturbed tuple and the recorded targets")
    return targets


def target_label(target):
    """Legend label of a nominal target; achieved ratios are reported separately."""
    return "unperturbed" if target == 0 else f"target {target:g}"


def plot_continuous(payload, figs, *, population):
    """Exact population error/remainder beside the simulated, independently calibrated comparison."""
    check_continuous_population(payload, population)
    targets = continuous_targets(payload)
    rows = sorted(population["rows"], key=lambda r: r["tau"])
    taus = np.array([r["tau"] for r in rows])
    error = np.array([r["Dc_population"] for r in rows])
    remainder = np.array([r["R_population"] for r in rows])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), layout="constrained")
        ax = axes[0]
        ax.loglog(taus, error, "o-", ms=4, lw=1.2,
                  label=r"$\mathcal{D}_{\mathrm{c}}$")
        ax.loglog(taus, remainder, "s--", ms=4, lw=1.2,
                  label=r"$\mathfrak{R}(\tau)$")
        ax.loglog(taus, error[0] / taus[0] * taus, ":", color=".45", lw=1,
                  label="slope 1 guide")
        ax.set_ylabel("squared error / remainder")
        ax.set_title("(a) Exact error and remainder", fontsize=10)
        ax.legend(fontsize=8)
        ax = axes[1]
        scores = []
        for key, marker, color in (
                ("remainder", "o-", "#0072B2"),
                ("balanced", "s-", "#555555"),
                ("estimator", "^-", "#D55E00")):
            cells = sorted((r for r in payload["regimes"] if r["regime"] == key),
                           key=lambda r: r["tau"])
            normalised = [r["Dc"] / (r["Epi"] + r["R"]) for r in cells]
            scores += normalised
            ax.semilogx([r["tau"] for r in cells], normalised, marker,
                         color=color, ms=4, lw=1.2, label=target_label(targets[key]))
        ax.axhline(1, color=".45", lw=.8, ls=":")
        ax.set_ylim(min(.55, min(scores) - .03), max(1.11, max(scores) + .08))
        ax.set_ylabel(r"$\mathcal{D}_{\mathrm{c}}/(\mathcal{E}_\pi+\mathfrak{R}(\tau))$",
                      fontsize=10)
        ax.set_title("(b) Calibrated residual regimes", fontsize=10)
        ax.legend(loc="lower left", ncol=3,
                  fontsize=7.4, columnspacing=.8, handlelength=1.4)
        for ax in axes:
            ax.set_xticks(taus)
            ax.set_xticklabels([rf"$1/{round(1/t)}$" for t in taus], fontsize=8)
            ax.minorticks_off()
            ax.set_xlabel(r"$\tau=T/N$")
            ax.grid(alpha=.2)
        save_figure(fig, figs, "fig_tau_continuous.pdf")


def draw(results_dir, figs_dir):
    """Write fig_twosided_grid.pdf and fig_tau_continuous.pdf into ``figs_dir``; return their paths."""
    os.makedirs(figs_dir, exist_ok=True)
    val, _, summary = load_sweep(results_dir, BASE, "val (Fig 1)")
    simulated, population = load_continuous(results_dir)
    written = [draw_twosided_grid(val["rows"], summary["D_over_E_min"], summary["D_over_E_max"], figs_dir)]
    plot_continuous(simulated, figs_dir, population=population)
    written.append(os.path.join(figs_dir, "fig_tau_continuous.pdf"))
    return written
