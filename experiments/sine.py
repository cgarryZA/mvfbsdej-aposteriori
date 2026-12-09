"""Sine-terminal benchmark sweep with endogenous nonzero M^pi.

The forward equation is decoupled, so the exact discrete tuple, including the orthogonal martingale M^pi
(the Kunita-Watanabe remainder of sin(k X_N)), is closed form; D_pi is measured against that tuple.

``compute(PAPER, results_dir)`` writes sine/mnonzero.json.
"""
import os

import numpy as np

from .common import results_io
from mvfbsdej import sine
from .common.rowchecks import row_effectivity
from .common.statistics import safe_log_corr

RESULT = "sine/mnonzero.json"

# The largest E_pi accepted for the exact sine tuple, whose residuals vanish to round-off at this scale;
# a larger value means the reference is not exact.
EXACT_EPI_TOL = 1e-24

PAPER = {
    "grids": [20, 40, 80],
    "modes": ["X", "Y", "Z", "U", "M", "all"],
    "eps": [1e-3, 1e-2, 1e-1],
    "n_paths": 200_000,
    "n_seeds": 5,
}


def run(grids, modes, eps_list, n_paths, n_seeds):
    p = dict(sine.DEFAULT)
    rows, floors, mmass = [], [], {}
    ident_maxse = 0.0
    for N in grids:
        tau = p["T"] / N
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            ex = sine.simulate_exact(p, N, tau, n_paths, rng)
            ex_Epi, _ = sine.estimators(p, ex, ex["X"], ex["Y"], ex["Z"],
                                        ex["U"], ex["M"], N, tau)
            floors.append(float(ex_Epi))
            if not np.isfinite(ex_Epi) or ex_Epi > EXACT_EPI_TOL:
                raise RuntimeError(f"sine exactness floor failed: N={N} seed={seed} "
                                   f"Epi(exact)={ex_Epi:.3e}")
            dM = ex["M"][:, 1:] - ex["M"][:, :N]
            for v in (dM, dM * ex["dW"], dM * ex["dNc"]):
                se = np.abs(v.mean(axis=0)) / (v.std(axis=0) / np.sqrt(n_paths) + 1e-300)
                ident_maxse = max(ident_maxse, float(se.max()))
            if seed == 0:
                mmass[str(N)] = float(np.mean(ex["M"][:, N] ** 2))
            for mode in modes:
                for eps_p in eps_list:
                    Xh, Yh, Zh, Uh, Mh = sine.perturb(ex, mode, eps_p, N, tau)
                    Epi, Rpi = sine.estimators(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau)
                    Dpi = sine.true_error(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau)
                    rows.append(dict(N=N, seed=seed, mode=mode, eps=eps_p,
                                     Epi=Epi, Dpi=Dpi, Rpi=Rpi))
    if ident_maxse > 6.0:
        raise RuntimeError(f"sine dM admissibility identity beyond 6 SE: {ident_maxse:.2f}")
    return p, rows, floors, mmass, ident_maxse


def summarise(rows, p):
    """The D/E band and spread, the log-log correlation of E against D over rows, and the terminal alpha of p. Every
    Epi and Dpi must be finite and nonnegative and every Epi positive, else ValueError names the cell."""
    ratios = np.array([row_effectivity(r, "N", "seed", "mode", "eps") for r in rows])
    Es = [r["Epi"] for r in rows]
    Ds = [r["Dpi"] for r in rows]
    return dict(band=[float(ratios.min()), float(ratios.max())],
                spread=float(ratios.max() / ratios.min()),
                loglog_corr_E_vs_D=safe_log_corr(Es, Ds),
                alpha=sine.alpha_terminal(p))


def compute(settings, results_dir):
    """Run the sweep with ``settings`` (keys of PAPER), write sine/mnonzero.json
    under results_dir and return its path. A sweep with no grids, modes, amplitudes or seeds raises ValueError
    before any path is drawn, and the summary is evaluated before the file is written, so a failure leaves the
    previous file untouched."""
    grids, modes, eps_list = (list(settings[k]) for k in ("grids", "modes", "eps"))
    n_paths, n_seeds = settings["n_paths"], settings["n_seeds"]
    if not (grids and modes and eps_list and n_seeds >= 1):
        raise ValueError(f"sine.compute: no measured cells (grids={grids}, modes={modes}, "
                         f"eps={eps_list}, n_seeds={n_seeds}); each must be non-empty")
    p, rows, floors, mmass, ident_maxse = run(grids, modes, eps_list, n_paths, n_seeds)
    summary = dict(exactness_floor_max=float(max(floors)),
                   M_mass_by_grid=mmass,
                   dM_identity_max_se=ident_maxse,
                   grids=grids, n_seeds=n_seeds, n_paths=n_paths,
                   modes=modes, eps=eps_list)
    payload = dict(
        experiment="aposteriori_sine_mnonzero",
        params=p, rows=rows, summary=summary)
    derived = summarise(rows, p)
    out = os.path.join(results_dir, RESULT)
    results_io.write_json(out, payload)
    Mfin = mmass[str(max(grids))]
    print(f"band={derived['band']} spread={derived['spread']:.3f} corr={derived['loglog_corr_E_vs_D']:.4f} "
          f"floor={summary['exactness_floor_max']:.2e} "
          f"M_mass(N={max(grids)})={Mfin:.3e} identity_max_SE={ident_maxse:.2f}")
    print(f"wrote {out}")
    return out
