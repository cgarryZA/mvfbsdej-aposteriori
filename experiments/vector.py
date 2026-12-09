"""Measure estimator effectivity across matrix ranks and perturbation directions in the vector benchmark.

``compute(PAPER, results_dir)`` writes linear/vector.json.
"""
import os
import time

import numpy as np

from .common import results_io
from .common import rowchecks
from .common.rowchecks import coverage_problems
from .common.statistics import safe_log_corr
from .common.reporting import format_corr
from .common.seeds import calibration_rng
from mvfbsdej.vector import (
    DEFAULT, DIRECTIONAL_MODES, PICARD_MAX_ITERS, make_case, case_diagnostics, simulate_exact,
    perturb, directional_peak, trivial_direction, estimators, true_error)

RESULT = "linear/vector.json"

# The largest E_pi accepted for the exact vector tuple;
# a larger value means the reference is not exact.
EXACT_EPI_TOL = 1e-12

PAPER = {
    "cases": ["m<n", "m=n", "m>n"],
    "grids": [20, 40, 80, 160],
    "eps": [1e-3, 1e-2, 1e-1, 3e-1],
    "modes": ["X", "Y", "Z", "U", "M", "all", "Xran", "Xker", "Yran", "Yker"],
    "n_paths": 120000,
    "seed": 0,
}


def effectivity(r):
    """The effectivity D_pi/E_pi of one measured row, with ValueError naming its case, mode, grid and amplitude."""
    return rowchecks.row_effectivity(r, "case", "mode", "M", "eps")


def check_axes(cases, grids, eps_list, modes, where):
    """Raise ValueError unless every axis of the sweep is nonempty with distinct values and every mode is known."""
    for label, values in (("cases", cases), ("grids", grids), ("eps", eps_list), ("modes", modes)):
        if not values:
            raise ValueError(f"{where}: the sweep declares no {label}")
        if len(set(values)) != len(values):
            raise ValueError(f"{where}: repeated values in {label} {list(values)}")
    unknown = [m for m in modes if m not in PAPER["modes"]]
    if unknown:
        raise ValueError(f"{where}: unknown modes {unknown}")


def check_design(rows, cases, grids, eps_list, modes, where):
    """Raise ValueError unless the axes pass check_axes and rows hold exactly one row for each (case, M, mode, eps)
    of their Cartesian product: a measured row with a defined effectivity where the model geometry has a direction,
    an inapplicable placeholder where it has none."""
    check_axes(cases, grids, eps_list, modes, where)
    geometry = {c: make_case(c)["G"] for c in cases}
    keys = [(r.get("case"), r.get("M"), r.get("mode"), r.get("eps")) for r in rows]
    cells = [(c, M, mode, eps) for c in cases for M in grids for mode in modes for eps in eps_list]
    problems = coverage_problems(keys, cells)
    if problems:
        raise ValueError(f"{where}: rows do not cover the declared (case, M, mode, eps) cells once: "
                         + ", ".join(problems))
    for key, r in zip(keys, rows):
        placeholder = trivial_direction(key[2], geometry[key[0]])
        if bool(r.get("applicable")) == placeholder:
            raise ValueError(f"{where}: cell {key} is recorded as "
                             f"{'applicable' if r.get('applicable') else 'inapplicable'}, but the geometry has "
                             f"{'no' if placeholder else 'a'} direction there")
        if not placeholder:
            effectivity(r)


def run_case(case, grids, eps_list, modes, n_paths, seed):
    p = make_case(case)
    G = p["G"]
    diagnostics = case_diagnostics(p)
    rng = np.random.default_rng(seed)
    # Calibration batch A for the directional modes: an independent stream with the same
    # path count. Scales are frozen on A and applied unchanged to the scoring batch.
    rng_cal = calibration_rng(seed)
    directional = [m for m in modes if m in DIRECTIONAL_MODES and not trivial_direction(m, G)]
    rows = []
    diag = []
    for N in grids:
        tau = p["T"] / N
        ex = simulate_exact(p, N, tau, n_paths, rng)
        ref_mean = ex["X"].mean(0)
        ex_cal = simulate_exact(p, N, tau, n_paths, rng_cal) if directional else None
        peak = {mode: directional_peak(ex_cal, mode, G) for mode in directional}
        del ex_cal
        ex_Epi = estimators(p, ex, ex["X"], ex["Y"], ex["Z"], ex["U"],
                           np.zeros_like(ex["Y"]), N, tau,
                           mhat=ex["mm"])[0]
        if not (ex_Epi < EXACT_EPI_TOL):
            raise RuntimeError(
                f"exactness check failed for case {case}, N={N}: "
                f"Epi(exact)={ex_Epi:.3e} (Riccati decoupling broken); "
                f"Picard residual={ex['picard']['resid']:.3e}")
        diag.append(dict(case=case, M=N, tau=tau, ex_Epi=float(ex_Epi),
                         picard_resid=float(ex["picard"]["resid"]),
                         picard_iters=int(ex["picard"]["iters"]),
                         picard_tol=float(ex["picard"]["tol"]),
                         worst_cond_solve=float(ex["worst_cond_solve"])))
        for mode in modes:
            if trivial_direction(mode, G):
                for eps in eps_list:
                    rows.append(dict(case=case, mode=mode, eps=eps, M=N, tau=tau,
                                     applicable=False, reason="zero-dimensional subspace",
                                     Epi=None, Dpi=None, Rpi=None))
                continue
            for eps in eps_list:
                # A calibration peak below 1e-150 is a zero direction (its square is near the float64 underflow
                # range), so the scale is 0 instead of eps / peak; directional_peak documents the same rule.
                scale = ((0.0 if peak[mode] < 1e-150 else eps / peak[mode])
                         if mode in DIRECTIONAL_MODES else None)
                Xh, Yh, Zh, Uh, Mh = perturb(ex, mode, eps, G=G, dir_scale=scale)
                Epi, Rpi = estimators(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau,
                                     mhat=ex["mm"] + (Xh.mean(0) - ref_mean))
                Dpi = true_error(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau)
                row = dict(case=case, mode=mode, eps=eps, M=N, tau=tau,
                           applicable=True, reason=None,
                           Epi=Epi, Dpi=Dpi, Rpi=Rpi)
                if scale is not None:
                    shift = (Xh - ex["X"]) if mode.startswith("X") else (Yh - ex["Y"])
                    achieved = float(np.max(np.mean((shift ** 2).sum(axis=-1), axis=0)))
                    row.update(calibration_scale=scale,
                               calibration_rel_dev=abs(achieved / eps ** 2 - 1.0))
                rows.append(row)
    return rows, diag, diagnostics


def case_summary(rows, case):
    """The D/E band and log-log correlation of one rank case over all its applicable rows; raises ValueError naming
    the cell of an applicable row without a defined effectivity and RuntimeError when the case has no applicable
    row."""
    measured = [r for r in rows if r["case"] == case and r["applicable"]]
    if not measured:
        raise RuntimeError(f"case {case}: no measured rows among {sum(r['case'] == case for r in rows)}; "
                           f"cannot form a measured band")
    dE = np.array([effectivity(r) for r in measured], dtype=float)
    corr = safe_log_corr([r["Epi"] for r in measured],
                         [r["Dpi"] for r in measured])
    return dict(D_over_E_min=float(dE.min()),
                D_over_E_max=float(dE.max()),
                loglog_corr=results_io.finite_or_none(corr))


def require_informative(rows, case):
    """Raise RuntimeError with the INSPECT verdict of the rank case when every applicable row of it records Dpi = 0,
    so the case cannot establish the effectivity diagnostic. The recorded Dpi decide, not their ratios to Epi, which
    can round to zero for a positive error."""
    if not any(r["Dpi"] > 0 for r in rows if r["case"] == case and r["applicable"]):
        raise RuntimeError(f"INSPECT (vector rank case {case}). Dpi = 0 in every applicable cell. The effectivity "
                           "band is [0, 0] and the log-log correlation is undefined.")


def compute(settings, results_dir):
    """Run every rank case with ``settings`` (keys of PAPER), write linear/vector.json
    under results_dir and return its path. When an applicable row of a rank case has no defined finite effectivity
    this raises ValueError naming its cell, and when every applicable Dpi of a rank case is zero it raises
    RuntimeError with that case's INSPECT verdict; either way it writes nothing."""
    cases, grids, eps_list, modes = (list(settings[k])
                                     for k in ("cases", "grids", "eps", "modes"))
    n_paths, seed = settings["n_paths"], settings["seed"]
    check_axes(cases, grids, eps_list, modes, "vector study settings")
    out = os.path.join(results_dir, RESULT)
    print("=== a-posteriori vector rank-case validation (coupling-matrix rank cases) ===",
          flush=True)
    print(f"started {time.strftime('%H:%M:%S')}  cases={cases} grids={grids} "
          f"eps={eps_list} n_paths={n_paths}", flush=True)
    t0 = time.time()
    rows = []
    exact_diag = []
    case_diag = {}
    for case in cases:
        tc = time.time()
        rc, dg, diagnostics = run_case(case, grids, eps_list, modes,
                                       n_paths, seed)
        check_design(rc, [case], grids, eps_list, modes, f"vector study case {case}")
        rows += rc
        exact_diag += dg
        case_diag[case] = diagnostics
        v = case_summary(rc, case)
        require_informative(rc, case)
        print(f"  case {case:4s}: D/E [{v['D_over_E_min']:.3f},{v['D_over_E_max']:.3f}] "
              f"corr={format_corr(v['loglog_corr'])}  ({time.time()-tc:.1f}s)", flush=True)

    payload = dict(experiment="aposteriori_linear_vector",
                   base=DEFAULT, cases=cases, grids=grids, eps=eps_list,
                   modes=modes, n_paths=n_paths, seed=seed,
                   rows=rows,
                   exactness=exact_diag,
                   case_diagnostics=case_diag,
                   _config=dict(picard_max_iters=PICARD_MAX_ITERS),
                   elapsed_s=round(time.time() - t0, 1))
    results_io.write_json(out, payload)
    print(f"wrote {out}", flush=True)
    return out
