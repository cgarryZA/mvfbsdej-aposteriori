"""Two-sided validation sweep on the continuous-mark benchmark.

``compute(PAPER, results_dir)`` computes the estimator and the error of perturbed candidates for every grid, mode
and amplitude and writes them to RESULT under results_dir.
"""
import os

from ..common import results_io
from mvfbsdej.marks import continuous
from .sweep import effectivity, sweep  # noqa: F401 (effectivity: the ratio of this study's rows)

RESULT = "marks/continuous.json"

PAPER = {
    "grids": [20, 40, 80, 160],
    "n_paths": 100_000,
    "seed": 0,
    "modes": ["X", "Y", "Z", "Uon", "Uoff", "M", "all"],
    "eps": [1e-2, 1e-1, 3e-1],
}


def compute(settings, results_dir):
    """Run the sweep with ``settings`` (keys of PAPER), write it to RESULT under results_dir and return its path."""
    grids, modes, eps_list = (list(settings[k]) for k in ("grids", "modes", "eps"))
    n_paths, seed = settings["n_paths"], settings["seed"]
    p = dict(continuous.DEFAULT)
    rows, exactness = [], []
    for N, tau, E0, cells in sweep(continuous, p, grids, modes, eps_list, n_paths, seed):
        exactness.append(dict(N=N, Epi_exact=E0))
        for mode, eps, out, D in cells:
            rows.append(dict(N=N, tau=tau, mode=mode, eps=eps,
                             Epi=out["Epi"], Dpi=D,
                             E_X0=out["E_X0"], E_YT=out["E_YT"],
                             E_CX=out["E_CX"], E_CY=out["E_CY"]))
        print(f"  N={N:4d}: E_pi(exact)={E0:.3e}, "
              f"{len(modes) * len(eps_list)} perturbed cells", flush=True)

    art = dict(experiment="aposteriori_contmark", params=p, J=continuous.J,
               chi=list(map(float, continuous.CHI)), grids=grids, n_paths=n_paths,
               eps=eps_list, modes=modes, seed=seed, rows=rows, exactness=exactness)
    out_path = os.path.join(results_dir, RESULT)
    results_io.write_json(out_path, art)
    print(f"wrote {out_path}")
    return out_path
