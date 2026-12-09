"""Effectivity sweep on the full-tuple-law scalar benchmark.

The law is scored with an oracle control-variate baseline, not with the empirical-law estimator a
solver would use.

``compute(PAPER, results_dir)`` writes linear/fulllaw.json.
"""
import os
import time

import numpy as np

from .common import results_io
from .common.rowchecks import check_squared, rows_with_ratio
from mvfbsdej.util import safe_ratio
from .common.statistics import safe_log_corr
from .common.reporting import format_corr, require_conditions
from mvfbsdej.fulllaw import DEFAULT, simulate_exact, perturb, estim_and_Dpi

RESULT = "linear/fulllaw.json"

# The largest E_pi accepted for the exact full-law tuple;
# a larger value means the reference is not exact.
EXACT_EPI_TOL = 1e-10

PAPER = {
    "grids": [20, 40, 80, 160],
    "eps": [1e-3, 1e-2, 1e-1, 3e-1],
    "modes": ["X", "Y", "Z", "U", "M", "all"],
    "n_paths": 120000,
    "seed": 0,
}


def summarise(rows, modes):
    """The D/E band and log-log correlation over the rows with a ratio, overall and per mode, the acceptance
    condition (name, observed, requirement, holds) that every D/E ratio is finite. Every row's Epi
    and Dpi must be finite and nonnegative; a row with Epi = Dpi = 0 has no ratio and is left out, a row with
    Epi = 0 < Dpi raises ValueError naming its grid, mode and eps, and RuntimeError is raised when no row is left."""
    for r in rows:
        check_squared({"Epi": r.get("Epi"), "Dpi": r.get("Dpi")},
                      f"row (M {r.get('M')}, mode {r.get('mode')}, eps {r.get('eps')})")
    good = rows_with_ratio(rows, "M", "mode", "eps")
    if not good:
        raise RuntimeError("full-law study: no row has Epi > 0, so the D/E band is undefined")
    dE = np.array([safe_ratio(r["Dpi"], r["Epi"]) for r in good])
    nonfinite = int(np.count_nonzero(~np.isfinite(dE)))
    corr = safe_log_corr([r["Epi"] for r in good], [r["Dpi"] for r in good])
    conditions = [("number of nonfinite D/E ratios", nonfinite, "0", nonfinite == 0)]
    summary = dict(D_over_E_min=float(dE.min()), D_over_E_max=float(dE.max()),
                   loglog_corr=results_io.finite_or_none(corr),
                   conditions=conditions)
    per_mode = {}
    for m in modes:
        mg = [r for r in good if r["mode"] == m]
        if not mg:
            continue
        rr = np.array([safe_ratio(r["Dpi"], r["Epi"]) for r in mg])
        cc = safe_log_corr([r["Epi"] for r in mg], [r["Dpi"] for r in mg])
        per_mode[m] = dict(D_over_E_min=float(rr.min()), D_over_E_max=float(rr.max()),
                           loglog_corr=results_io.finite_or_none(cc), n=len(mg))
    summary["per_mode"] = per_mode
    return summary


def compute(settings, results_dir):
    """Run the sweep with ``settings`` (keys of PAPER), write linear/fulllaw.json
    under results_dir and return its path; when a D/E ratio is not finite this raises RuntimeError naming the
    condition and the observed count, and writes nothing."""
    grids, eps_list, modes = (list(settings[k]) for k in ("grids", "eps", "modes"))
    n_paths, seed = settings["n_paths"], settings["seed"]
    out = os.path.join(results_dir, RESULT)
    p = dict(DEFAULT)

    print("=== a-posteriori full-tuple-law benchmark ===", flush=True)
    print(f"started {time.strftime('%H:%M:%S')}  lam(X,Y,Z,U)="
          f"({p['lamX']},{p['lamY']},{p['lamZ']},{p['lamU']})  grids={grids}",
          flush=True)
    t0 = time.time()
    rng = np.random.default_rng(seed)
    rows = []
    exact_diag = []
    for M in grids:
        tau = p["T"] / M
        ex = simulate_exact(p, M, tau, n_paths, rng)
        ref_means = tuple(ex[k].mean(0) for k in ("X", "Y", "Zp", "Up"))
        ex_Epi = estim_and_Dpi(p, ex, ref_means, ex["X"], ex["Y"], ex["Zp"], ex["Up"],
                               np.zeros_like(ex["Y"]), M, tau)[0]
        if not (ex_Epi < EXACT_EPI_TOL):
            raise RuntimeError(
                f"exactness failed M={M}: Epi(exact)={ex_Epi:.3e} "
                f"(full-law decoupling broken; Picard equation residual="
                f"{ex['picard']['eq_resid']:.3e} after {ex['picard']['iters']} iters)")
        pic = ex["picard"]
        exact_diag.append(dict(
            M=M, tau=tau, ex_Epi=float(ex_Epi),
            picard_iters=int(pic["iters"]),
            picard_max_iters=int(pic["max_iters"]),
            picard_eq_tol=float(pic["eq_tol"]),
            picard_eq_resid=float(pic["eq_resid"]),
            picard_iter_change=float(pic["iter_change"])))
        for mode in modes:
            for eps in eps_list:
                Xh, Yh, Zh, Uh, Mh = perturb(ex, mode, eps)
                Epi, Dpi = estim_and_Dpi(p, ex, ref_means, Xh, Yh, Zh, Uh, Mh, M, tau)
                rows.append(dict(mode=mode, eps=eps, M=M, tau=tau, Epi=Epi, Dpi=Dpi))
        print(f"  M={M:4d}: exactness Epi={ex_Epi:.2e} OK", flush=True)

    summary = summarise(rows, modes)
    band = f"[{summary['D_over_E_min']:.3f},{summary['D_over_E_max']:.3f}]"
    print(f"\n[full-law] D/E {band} corr={format_corr(summary['loglog_corr'])}", flush=True)
    for m, s in summary["per_mode"].items():
        print(f"    perturb {m:>3}: D/E [{s['D_over_E_min']:.3f},"
              f"{s['D_over_E_max']:.3f}] corr={format_corr(s['loglog_corr'])}", flush=True)
    require_conditions("full-law study", summary["conditions"])
    payload = dict(experiment="aposteriori_linear_fulllaw",
                   base=p, grids=grids, eps=eps_list, modes=modes,
                   n_paths=n_paths, seed=seed, rows=rows,
                   exactness=exact_diag,
                   elapsed_s=round(time.time() - t0, 1))
    results_io.write_json(out, payload)
    print(f"wrote {out}", flush=True)
    return out
