"""Effectivity sweep on the exactly simulated NIG infinite-activity benchmark.

``compute(PAPER, results_dir)`` writes marks/nig.json.
"""
import os
import time

import numpy as np

from ..common import results_io
from mvfbsdej.marks import nig
from .sweep import sweep
from ..common.rowchecks import check_squared, rows_with_ratio
from ..common.statistics import safe_log_corr
from ..common.reporting import require_conditions

RESULT = "marks/nig.json"

PAPER = {
    "grids": [20, 40, 80, 160],
    "amps": [1e-3, 1e-2, 1e-1, 3e-1],
    "modes": ["X", "Y", "Z", "Uon", "Uoff", "M", "all"],
    "n_paths": 120000,
    "seed": 0,
}


def band_study(p, grids, amps, modes, n_paths, seed):
    """Effectivity rows over grids x amps x perturbation modes, and the exact tuple's E_pi once per grid."""
    rows, exactness = [], []
    for N, tau, e0, cells in sweep(nig, p, grids, modes, amps, n_paths, seed,
                                              exact_tol=1e-18):
        exactness.append(dict(N=N, exact_floor=float(e0)))
        for mode, amp, out, D in cells:
            rows.append(dict(N=N, tau=tau, mode=mode, amp=amp,
                             Epi=float(out["Epi"]), Dpi=float(D)))
    return rows, exactness


def positive_rows(rows):
    """The rows with a positive E_pi, after requiring both squared scores of every row to be finite and nonnegative;
    ValueError names the grid, mode and amplitude of a bad row. A row with E_pi = D_pi = 0 has no ratio and is left out;
    a row with E_pi = 0 < D_pi raises ValueError naming its grid, mode and amplitude."""
    for r in rows:
        check_squared({"Epi": r.get("Epi"), "Dpi": r.get("Dpi")},
                      f"row (grid {r.get('N')}, mode {r.get('mode')}, amp {r.get('amp')})")
    return rows_with_ratio(rows, "N", "mode", "amp")


def compute(settings, results_dir):
    """Run the sweep with ``settings`` (keys of PAPER), write marks/nig.json under
    results_dir and return its path. The study accepts finite positive D/E ratios and reports the observed band and
    log-log correlation; when a condition fails it raises RuntimeError naming the condition, the observed value and
    the requirement, and writes nothing."""
    grids, amps, modes = (list(settings[k]) for k in ("grids", "amps", "modes"))
    n_paths, seed = settings["n_paths"], settings["seed"]
    out = os.path.join(results_dir, RESULT)
    p = dict(nig.DEFAULT)
    t0 = time.time()
    print("=== a-posteriori exact infinite-activity benchmark (symmetric NIG) ===", flush=True)
    print(f"started {time.strftime('%H:%M:%S')}  grids={grids} amps={amps} "
          f"n_paths={n_paths} types={nig.J}", flush=True)
    rows, exactness = band_study(p, grids, amps, modes, n_paths, seed)
    good = positive_rows(rows)
    if not good:
        raise RuntimeError("NIG study: no row has Epi > 0, so the D/E band is undefined")
    rr = np.array([r["Dpi"] / r["Epi"] for r in good])
    corr = safe_log_corr([r["Epi"] for r in good], [r["Dpi"] for r in good])
    energy = p["delta"] / p["alpha"]
    print(f"\n[nigmark] band [{rr.min():.3f}, {rr.max():.3f}]  corr={corr:.3f}", flush=True)
    require_conditions("NIG study", [
        ("number of nonfinite D/E ratios", int(np.count_nonzero(~np.isfinite(rr))), "0", bool(np.isfinite(rr).all())),
        ("min D/E", float(rr.min()), "> 0", bool(rr.min() > 0))])
    payload = dict(
        experiment="aposteriori_nigmark",
        base=p, grids=grids, amps=amps, modes=modes,
        n_paths=n_paths, seed=seed, J=nig.J, chi=list(nig.CHI),
        levy=dict(energy=float(energy)),
        rows=rows, exactness=exactness,
        elapsed_s=round(time.time() - t0, 1))
    results_io.write_json(out, payload)
    print(f"wrote {out}", flush=True)
    return out
