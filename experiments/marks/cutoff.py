"""Two-sided validation at infinite jump activity: band study, seed stability and truncation sweep.

``compute(PAPER, results_dir)`` writes marks/cutoff.json.
"""
import os

import numpy as np

from ..common import results_io
from mvfbsdej.marks import cutoff
from .sweep import effectivity, sweep

RESULT = "marks/cutoff.json"

PAPER = {
    "grids": [20, 40, 80],
    "n_paths": 100_000,
    "seed": 0,
    "modes": ["X", "Y", "Z", "Uon", "Uoff", "M", "all"],
    "eps_amp": [1e-2, 1e-1, 3e-1],
    "extra_seeds": [1, 2],
    "trunc_paths": 20_000,
    "trunc_sweep": [0.05, 0.02, 0.01, 0.005, 0.001],
    "trunc_N": 40,
    "trunc_amp": 1e-1,
}


def band_study(p, grids, modes, amps, n_paths, seed):
    """Effectivity rows over grids x modes x amps, and the exact tuple's E_pi once per grid."""
    rows, exactness = [], []
    for N, tau, E0, cells in sweep(cutoff, p, grids, modes, amps, n_paths, seed,
                                              drive="completed"):
        exactness.append(dict(N=N, Epi_exact=E0))
        for mode, amp, out, D in cells:
            rows.append(dict(N=N, tau=tau, mode=mode, eps=amp,
                             Epi=out["Epi"], Dpi=D,
                             E_X0=out["E_X0"], E_YT=out["E_YT"],
                             E_CX=out["E_CX"], E_CY=out["E_CY"]))
        print(f"  band N={N:3d} seed={seed}: E_pi(exact)={E0:.3e}, "
              f"{len(modes) * len(amps)} cells", flush=True)
    return rows, exactness


def seed_stability(p, rows0, grids, modes, amps, n_paths, extra_seeds):
    """Max per-cell relative ratio drift of every band cell rerun under extra seeds."""
    key = lambda r: (r["N"], r["mode"], r["eps"])
    base = {key(r): effectivity(r) for r in rows0}
    worst = 0.0
    per_seed = []
    for seed in extra_seeds:
        rows_s, _ = band_study(p, grids, modes, amps, n_paths, seed)
        drift = max(abs(effectivity(r) - base[key(r)]) / base[key(r)] for r in rows_s)
        worst = max(worst, drift)
        per_seed.append(dict(seed=seed, max_rel_drift=drift,
                             band=[float(min(effectivity(r) for r in rows_s)),
                                   float(max(effectivity(r) for r in rows_s))]))
    print(f"  stability: {len(rows0)} cells x {1 + len(extra_seeds)} seeds, "
          f"max per-cell ratio drift {worst:.2%}", flush=True)
    return dict(extra_seeds=list(extra_seeds), max_rel_drift=worst,
                per_seed=per_seed)


def truncation_study(p, cutoffs, n_paths, seed, N, amp):
    """The off-profile cell at every truncation level eta of cutoffs, scored three ways: full-measure D on the
    truncated drive, matched-measure D on it, and the completed drive at full measure. In these rows "eps" is the
    truncation level eta (p["eps"]); in the band rows it is the perturbation amplitude."""
    tau = p["T"] / N
    rows = []
    for eta in cutoffs:
        pe = dict(p, eps=eta)
        row = dict(eps=eta)
        # The truncated drive is scored against both error norms; the completed drive is its own simulation.
        for drive in ("truncated", "completed"):
            ex = cutoff.simulate_exact(pe, N, tau, n_paths, np.random.default_rng(seed),
                                   drive=drive)
            Xh, Yh, Zh, Uc, Mh = cutoff.perturb(ex, "Uoff", amp, N, tau)
            E = cutoff.estimators(pe, ex, Xh, Yh, Zh, Uc, Mh, N, tau)["Epi"]
            D_full = cutoff.true_error(pe, ex, Xh, Yh, Zh, Uc, Mh, N, tau, measure="full")
            if drive == "truncated":
                row["mismatch"] = D_full / E
                D_matched = cutoff.true_error(pe, ex, Xh, Yh, Zh, Uc, Mh, N, tau,
                                          measure="matched")
                row["matched"] = D_matched / E
            else:
                row["completed"] = D_full / E
        row["inflation_analytic"] = p["Lambda"] / cutoff.gram(eta, p["Lambda"])[2, 2]
        rows.append(row)
        print(f"  trunc eta={eta:<6g}: mismatch={row['mismatch']:.4f} "
              f"matched={row['matched']:.4f} completed={row['completed']:.4f} "
              f"(inflation {row['mismatch'] / row['matched']:.4f}, analytic "
              f"{row['inflation_analytic']:.4f})", flush=True)
    return rows


def compute(settings, results_dir):
    """Run the three studies with ``settings`` (keys of PAPER), write marks/cutoff.json
    under results_dir and return its path."""
    s = settings
    grids, modes, amps = list(s["grids"]), list(s["modes"]), list(s["eps_amp"])
    p = dict(cutoff.DEFAULT)
    rows, exactness = band_study(p, grids, modes, amps, s["n_paths"], s["seed"])
    stab = seed_stability(p, rows, grids, modes, amps, s["n_paths"], s["extra_seeds"])
    trunc = truncation_study(p, s["trunc_sweep"], s["trunc_paths"], s["seed"],
                             N=s["trunc_N"], amp=s["trunc_amp"])

    art = dict(experiment="aposteriori_infmark", params=p, J=cutoff.J,
               chi=list(map(float, cutoff.CHI)), grids=grids, n_paths=s["n_paths"],
               eps_amp=amps, modes=modes, seed=s["seed"],
               trunc_paths=s["trunc_paths"], trunc_N=s["trunc_N"], trunc_amp=s["trunc_amp"],
               rows=rows, exactness=exactness, seed_stability=stab, truncation_sweep=trunc)
    out_path = os.path.join(results_dir, RESULT)
    results_io.write_json(out_path, art)
    print(f"wrote {out_path}")
    return out_path
