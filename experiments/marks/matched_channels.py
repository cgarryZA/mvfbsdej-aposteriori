"""Compare a-posteriori effectivity across channels at matched true discrete error.

Each direction's amplitude is calibrated to a target D_pi on an independent batch A,
frozen, and the candidate is then scored on a fresh batch B; the achieved batch-B error
is recorded, not forced to the target. ``compute(PAPER, results_dir)`` writes one result
per entry of PAPER["runs"].

The three runs use the same seeds, so at each seed and grid the runs at different beta1 are paired on the same
calibration and scoring draws; the seeds are independent replicates.
"""
import math
import platform
from pathlib import Path

import numpy as np

from mvfbsdej.marks import continuous
from ..common.results_io import write_json
from ..common.seeds import calibration_rng

MODES = ("X", "Y", "Z", "Uon", "Uoff", "M")

PAPER = {
    "grids": [20, 40, 80, 160],
    "n_paths": 100_000,
    "seeds": [0, 1, 2],
    "runs": [
        {"result": "marks/matched_channels.json", "beta1": 1.0,
         "modes": list(MODES), "targets": [1e-4, 1e-3, 1e-2]},
        {"result": "marks/matched_beta03.json", "beta1": 0.3,
         "modes": ["Z", "Uon", "Uoff"], "targets": [1e-3]},
        {"result": "marks/matched_beta2.json", "beta1": 2.0,
         "modes": ["Z", "Uon", "Uoff"], "targets": [1e-3]},
    ],
}

# One result file per run.
RESULTS = tuple(run["result"] for run in PAPER["runs"])


def measured_error(ex, mode, amplitude, n, tau, params):
    candidate = continuous.perturb(ex, mode, amplitude, n, tau)
    return float(continuous.true_error(params, ex, *candidate, n, tau))


def unit_error(ex_cal, params, n, mode):
    """The true error of the unit-amplitude candidate on calibration batch ex_cal; the target amplitudes scale from it."""
    error = measured_error(ex_cal, mode, 1.0, n, float(params["T"]) / n, params)
    if not math.isfinite(error) or error <= 0:
        raise ValueError(f"Nonpositive calibration unit error for {mode} at N={n}")
    return error


def evaluate_one(unit_error, ex_score, params, n, mode, target):
    """Freeze the amplitude sqrt(target / unit_error) calibrated on batch A and score the candidate on ex_score."""
    tau = float(params["T"]) / n
    amplitude = math.sqrt(target / unit_error)
    candidate = continuous.perturb(ex_score, mode, amplitude, n, tau)
    d_pi = float(continuous.true_error(params, ex_score, *candidate, n, tau))
    out = continuous.estimators(params, ex_score, *candidate, n, tau)
    e_pi = float(out["Epi"])
    if not math.isfinite(e_pi) or e_pi <= 0:
        raise ValueError(f"Invalid estimator for {mode} at N={n}")
    return dict(mode=mode, target_Dpi=float(target), amplitude=amplitude,
                calibration_unit_Dpi=unit_error,
                Dpi=d_pi, Epi=e_pi,
                E_X0=float(out["E_X0"]), E_YT=float(out["E_YT"]),
                E_CX=float(out["E_CX"]), E_CY=float(out["E_CY"]))


def experiment(grids, paths, seeds, targets, beta1, modes):
    params = dict(continuous.DEFAULT)
    params["beta1"] = float(beta1)
    rows = []
    for seed in seeds:
        for n in grids:
            tau = params["T"] / n
            ex_cal = continuous.simulate_exact(params, n, tau, paths, calibration_rng(seed))
            unit = {mode: unit_error(ex_cal, params, n, mode) for mode in modes}
            del ex_cal
            ex = continuous.simulate_exact(params, n, tau, paths,
                                           np.random.default_rng(seed))
            for mode in modes:
                for target in targets:
                    row = evaluate_one(unit[mode], ex, params, n, mode, target)
                    row.update(seed=int(seed), N=int(n))
                    rows.append(row)
            del ex
            print(f"Completed beta1={beta1:g}, seed={seed}, N={n}", flush=True)
    return dict(experiment="aposteriori_matched_channels", params=params,
                modes=list(modes), grids=list(grids), seeds=list(seeds),
                targets=list(targets), n_paths=paths, rows=rows,
                runtime={"python": platform.python_version(), "numpy": np.__version__})


def _check_settings(settings):
    grids, seeds = settings["grids"], settings["seeds"]
    if not grids or any(n <= 0 for n in grids):
        raise ValueError("grids must contain positive integers")
    if settings["n_paths"] <= 1 or not seeds:
        raise ValueError("n_paths must exceed one and seeds cannot be empty")
    for run in settings["runs"]:
        targets, modes, beta1 = run["targets"], run["modes"], run["beta1"]
        if not targets or any(not math.isfinite(t) or t <= 0 for t in targets):
            raise ValueError(f"{run['result']}: targets must contain positive finite values")
        if not math.isfinite(beta1) or beta1 < 0:
            raise ValueError(f"{run['result']}: beta1 must be finite and nonnegative")
        if not modes or any(m not in MODES for m in modes):
            raise ValueError(f"{run['result']}: modes must be drawn from {MODES}")
        if any(len(x) != len(set(x)) for x in (grids, seeds, targets, modes)):
            raise ValueError("grids, seeds, targets and modes must not contain duplicates")


def compute(settings, results_dir):
    """Run every entry of ``settings["runs"]`` (keys of PAPER) and write each result under
    results_dir; return the list of written paths."""
    _check_settings(settings)
    paths = []
    for run in settings["runs"]:
        doc = experiment(settings["grids"], settings["n_paths"], settings["seeds"],
                         run["targets"], run["beta1"], run["modes"])
        out = Path(results_dir) / run["result"]
        write_json(str(out), doc)
        for mode in run["modes"]:
            ratios = [r["Dpi"] / r["Epi"] for r in doc["rows"] if r["mode"] == mode]
            print(f"{mode:5s}: D/E in [{min(ratios):.5g}, {max(ratios):.5g}]")
        print(f"Wrote {out}")
        paths.append(out)
    return paths
