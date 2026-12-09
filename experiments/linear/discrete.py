"""Sweeps on the scalar linear benchmark that compare the two-sided estimator E_pi with the discrete error D_pi of
perturbed candidates, each against the closed-form benchmark solution.

``compute(PAPER, results_dir)`` writes one result file per entry of ``PAPER["runs"]``: the base sweep, its two
repeat seeds, the strong and weak feedback variants, the zero exogenous diffusion variant and the particle-mean
law variant. A run's ``params`` override entries of the benchmark's ``DEFAULT``; ``particle_law`` scores with the
raw particle-mean law instead of the exact baseline mean.

Each grid of a run draws its paths from a fresh ``default_rng(seed)``. The base sweep and the strong-feedback,
weak-feedback, zero-diffusion and particle-law variants all use seed 0, so each variant is a paired comparison with
the base sweep on the same draws; the seed-1 and seed-2 runs are independent replicates of the base sweep.
"""
import os
import time

import numpy as np

from ..common import results_io
from ..common import rowchecks
from ..common.rowchecks import check_squared
from mvfbsdej.util import safe_ratio
from ..common.statistics import safe_log_corr
from ..common.reporting import format_corr, require_conditions
from mvfbsdej.linear.model import (
    DEFAULT, PICARD_MAX_ITERS, simulate_exact, perturb,
    estimators, true_error)

# The largest E_pi accepted for the exact Euler tuple under the oracle law;
# a larger value means the reference is not exact.
EXACT_EPI_TOL = 1e-10
# The particle-law sweep checks the Picard residual of the reference instead.
PARTICLE_PICARD_TOL = 1e-8
# The local bridge R_pi bounds E_pi from above (R/E >= 1); 0.99 allows for the round-off of both sums.
LOCAL_BRIDGE_MIN = 0.99

VALIDATION_GRIDS = (20, 40, 80, 160, 320)

PAPER = {
    "eps": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1],
    "modes": ["X", "Y", "Z", "U", "M", "all"],
    "n_paths": 200000,
    "runs": {
        "linear/discrete/base.json": {"grids": list(VALIDATION_GRIDS), "seed": 0},
        "linear/discrete/seed1.json": {"grids": list(VALIDATION_GRIDS), "seed": 1},
        "linear/discrete/seed2.json": {"grids": list(VALIDATION_GRIDS), "seed": 2},
        "linear/discrete/strongmono.json": {
            "grids": list(VALIDATION_GRIDS), "seed": 0, "params": {"beta1": 2.0, "beta2": 2.0}},
        "linear/discrete/weakmono.json": {
            "grids": list(VALIDATION_GRIDS), "seed": 0, "params": {"beta1": 0.3, "beta2": 0.3}},
        "linear/discrete/sigma0.json": {
            "grids": list(VALIDATION_GRIDS), "seed": 0, "params": {"sig0": 0.0}},
        "linear/discrete/particlelaw.json": {
            "grids": [20, 40, 80], "seed": 0, "particle_law": True},
    },
}

# One result file per sweep.
RESULTS = tuple(PAPER["runs"])


def run_cell(p, N, n_paths, modes, eps_list, seed, particle_law=False):
    tau = p["T"] / N
    rng = np.random.default_rng(seed)
    ex = simulate_exact(p, N, tau, n_paths, rng)
    ex_Epi = estimators(p, ex, ex["X"], ex["Y"], ex["Z"], ex["U"],
                        np.zeros_like(ex["Y"]), N, tau,
                        particle_law=particle_law)[0]
    picard_resid = float(ex["picard"]["resid"])
    decoupling_ok = (picard_resid < PARTICLE_PICARD_TOL) if particle_law else (ex_Epi < EXACT_EPI_TOL)
    if not decoupling_ok:
        raise RuntimeError(
            f"linear-validation exactness/decoupling check failed N={N}: "
            f"Epi(exact)={ex_Epi:.3e}, Picard residual={picard_resid:.2e}, "
            f"particle_law={particle_law} (Riccati/Picard decoupling broken)")
    diag = dict(N=N, tau=tau, ex_Epi=float(ex_Epi),
                picard_resid=picard_resid,
                picard_iters=int(ex["picard"]["iters"]),
                picard_tol=float(ex["picard"]["tol"]))
    rows = []
    for mode in modes:
        for eps in eps_list:
            Xh, Yh, Zh, Uh, Mh = perturb(ex, mode, eps, N, tau)
            Epi, Rpi = estimators(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau,
                                  particle_law=particle_law)
            Dpi = true_error(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau)
            rows.append(dict(mode=mode, eps=eps, N=N, tau=tau, Epi=Epi, Dpi=Dpi, Rpi=Rpi))
    return rows, diag


def effectivity(r):
    """The effectivity D_pi/E_pi of a saved row, with ValueError naming its grid, mode and amplitude."""
    return rowchecks.row_effectivity(r, "N", "mode", "eps")


def summarise(rows, grids, oracle_law=True):
    """The effectivity summary of every cell of a sweep's rows over grids: the D/E band overall and per grid, the
    log-log correlation of E against D, the local-bridge R/E range and the PASS/INSPECT verdict.

    Every Epi, Dpi and Rpi must be finite and nonnegative, every Epi positive and every D/E finite, else ValueError
    names the cell. A
    cell with Dpi = 0 contributes zero to the band; the log-log correlation takes the cells with Dpi > 0 and the
    cells it leaves out are listed. The verdict is PASS when every local-bridge R/E is at least 0.99; the band and the
    correlation are reported as measured.

    Under the oracle law the exact tuple has no residual and the population effectivity of a martingale-only
    perturbation (mode M) is one; for an oracle-law sweep martingale_max_dev is the largest distance of those rows'
    measured ratios from one, and for a particle-law sweep it is None."""
    if not rows:
        raise RuntimeError("no cells in the sweep; cannot summarise the effectivity band")
    for r in rows:
        check_squared({k: r[k] for k in ("Epi", "Dpi", "Rpi")}, f"cell (N={r['N']}, {r['mode']}, eps={r['eps']})")
    zero = [(r["N"], r["mode"], r["eps"]) for r in rows if r["Epi"] == 0]
    if zero:
        raise ValueError(f"Epi = 0 at (N, mode, eps) {zero[:5]}, where the effectivity D/E is undefined")
    log_excluded = [[r["N"], r["mode"], r["eps"]] for r in rows if r["Dpi"] == 0]
    dE = np.array([effectivity(r) for r in rows])
    corr = safe_log_corr([r["Epi"] for r in rows], [r["Dpi"] for r in rows])
    per_grid = {}
    for N in grids:
        rr = [effectivity(r) for r in rows if r["N"] == N]
        if rr:
            per_grid[str(N)] = [float(min(rr)), float(max(rr))]
    R_over_E = [safe_ratio(r["Rpi"], r["Epi"]) for r in rows]
    R_over_E_min, R_over_E_max = float(np.min(R_over_E)), float(np.max(R_over_E))
    local_bridge_ok = bool(R_over_E_min >= LOCAL_BRIDGE_MIN)
    conditions = [("min local-bridge R/E", R_over_E_min, f">= {LOCAL_BRIDGE_MIN}", local_bridge_ok)]
    mart = np.array([effectivity(r) for r in rows if oracle_law and r["mode"] == "M"])
    return dict(
        martingale_max_dev=float(np.max(np.abs(mart - 1.0))) if mart.size else None,
        D_over_E_min=float(np.min(dE)), D_over_E_max=float(np.max(dE)),
        D_over_E_median=float(np.median(dE)),
        R_over_E_min=R_over_E_min, R_over_E_max=R_over_E_max,
        local_bridge_ok=local_bridge_ok,
        loglog_corr_E_vs_D=results_io.finite_or_none(corr), band_per_grid=per_grid,
        n_cells=len(rows), log_corr_excluded_cells=log_excluded, conditions=conditions,
        verdict=(f"PASS (local bridge). Rpi/Epi >= {LOCAL_BRIDGE_MIN} in every cell." if local_bridge_ok
                 else f"INSPECT (local bridge). Minimum Rpi/Epi = {R_over_E_min!r}, below {LOCAL_BRIDGE_MIN}."))


def run_sweep(p, grids, eps, modes, n_paths, seed, particle_law=False):
    """The result payload of one sweep over grids x modes x amplitudes with benchmark parameters p."""
    if abs(p["G"] - 1.0) > 1e-12:
        raise ValueError(
            f"this scalar validation assumes terminal G=1; got G={p['G']!r}")
    estimator_law_mode = "particle" if particle_law else "oracle_control_variate"
    t0 = time.time()
    rows = []
    exact_diag = []
    for N in grids:
        tc = time.time()
        rc, diag = run_cell(p, N, n_paths, modes, eps, seed, particle_law=particle_law)
        rows += rc
        exact_diag.append(diag)
        print(f"  grid N={N:4d} done ({time.time()-tc:.1f}s)", flush=True)

    return dict(
        experiment="aposteriori_linear_validation",
        params=p, grids=list(grids), eps=list(eps), modes=list(modes),
        n_paths=n_paths, seed=seed, rows=rows,
        estimator_law_mode=estimator_law_mode,
        exactness=exact_diag,
        _config=dict(picard_max_iters=PICARD_MAX_ITERS),
        elapsed_s=round(time.time() - t0, 1))


def compute(settings, results_dir):
    """Run every sweep of ``settings["runs"]`` and write each result file under ``results_dir``.

    A sweep is written only when its local-bridge condition holds; when it fails ``RuntimeError`` names the sweep,
    the observed minimum and the threshold, and the sweeps already written stay.

    Returns:
        The written paths, in the order of ``settings["runs"]``.
    """
    paths = []
    for name, run in settings["runs"].items():
        p = dict(DEFAULT, **run.get("params", {}))
        particle_law = bool(run.get("particle_law", False))
        print(f"=== linear closed-form validation: {name}  grids={run['grids']}  "
              f"n_paths={settings['n_paths']}  seed={run['seed']}  beta1={p['beta1']}  "
              f"beta2={p['beta2']}  sig0={p['sig0']}  particle_law={particle_law} ===", flush=True)
        payload = run_sweep(p, run["grids"], settings["eps"], settings["modes"],
                            settings["n_paths"], run["seed"], particle_law=particle_law)
        s = summarise(payload["rows"], payload["grids"], oracle_law=not particle_law)
        print(f"[effectivity] measured D/E band [{s['D_over_E_min']:.3f}, "
              f"{s['D_over_E_max']:.3f}] (median {s['D_over_E_median']:.3f})", flush=True)
        excluded = s["log_corr_excluded_cells"]
        if excluded:
            cells = ", ".join(f"({N}, {mode}, {eps!r})" for N, mode, eps in excluded)
            print("Cells with Dpi = 0 are included in the effectivity band and omitted from the log-log "
                  f"correlation. Affected cells (N, mode, eps) = {cells}.", flush=True)
        corr = s["loglog_corr_E_vs_D"]
        print(f"Log-log correlation = {'undefined' if corr is None else format_corr(corr)} "
              f"({s['n_cells'] - len(excluded)} of {s['n_cells']} cells used).", flush=True)
        print(f"[local-bridge R/E] in [{s['R_over_E_min']:.2f}, {s['R_over_E_max']:.2f}]", flush=True)
        print(s["verdict"], flush=True)
        require_conditions(f"linear validation sweep {name}", s["conditions"])
        out = os.path.join(results_dir, name)
        results_io.write_json(out, payload)
        print(f"wrote {out}", flush=True)
        paths.append(out)
    return paths
