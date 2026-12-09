"""Refinement of the fine reference in the simulated continuous-time comparison: the same coarse candidates, built
once from one set of driving paths, are scored against Euler references of successively finer grids built from those
same paths.

The amplitudes of the candidates are calibrated on an independent batch A and frozen. The scoring batch B is drawn
once on the finest reference level and is not used for calibration.
``compute(PAPER, results_dir)`` writes linear/continuous/refinement.json.
"""
import os

from .protocol import (
    COARSE_GRIDS, REFERENCE_LEVELS, TARGETS, calibrate, candidates, draw, loglog_slope, spawn_streams)
from ...common import results_io
from mvfbsdej.linear import model
from mvfbsdej.linear.continuous import coarsen, continuous_error, path_remainder
from mvfbsdej.linear.model import build_discrete

RESULT = "linear/continuous/refinement.json"
PAPER = {
    "levels": list(REFERENCE_LEVELS),
    "coarse": list(COARSE_GRIDS),
    "n_paths": 60000,
    "n_calibration_paths": 60000,
    "seeds": [0, 1, 2],
}
REGIMES = tuple(name for name, _ in TARGETS)
BAND_EDGE_KEYS = tuple(f"{name}_{edge}" for name in REGIMES for edge in ("lo", "hi"))


def fixed_candidates(p, finest_dW, finest_dNc, x0, coarse_grids, frozen):
    """The scoring-batch candidates of every coarse grid, built once from the finest increments.

    The finest reference level is the number of columns of ``finest_dW``.

    Args:
        frozen: the calibration of protocol.calibrate; it is required, and nothing here
            reads the scoring paths to choose an amplitude.
    """
    out = {}
    for N in coarse_grids:
        tau = p["T"] / N
        dW_c, dNc_c = coarsen(finest_dW, finest_dNc, finest_dW.shape[1] // N)
        coarse = build_discrete(p, N, tau, dW_c, dNc_c, x0)
        out[N] = list(candidates(p, coarse, N, tau, frozen[N]))
    return out


def score_level(p, finest_dW, finest_dNc, x0, level, cands, frozen):
    """Normalised-error band edges and the baseline proxy diagnostics at one reference level, for fixed candidates."""
    T, nu1 = p["T"], p["nu1"]
    tau_f = T / level
    finest = finest_dW.shape[1]
    if finest % level:
        raise ValueError(f"reference level {level} does not divide the finest level {finest}")
    if level == finest:
        dW_f, dNc_f = finest_dW, finest_dNc
    else:
        dW_f, dNc_f = coarsen(finest_dW, finest_dNc, finest // level)
    fine = build_discrete(p, level, tau_f, dW_f, dNc_f, x0)

    baseline, scores = [], {name: [] for name in REGIMES}
    for N, grid in cands.items():
        R = frozen[N]["R"]
        R_proxy = path_remainder(fine, N, level // N)
        for cand in grid:
            Dc = continuous_error(cand["tuple"], fine, N, level // N, tau_f, nu1)
            scores[cand["regime"]].append(Dc / (cand["Epi"] + R))
            if cand["target_ratio"] == 0.0:
                baseline.append((T / N, Dc, R_proxy))

    taus = [r[0] for r in baseline]
    dcr = [r[1] / r[2] for r in baseline if r[2] > 0]
    if not dcr:
        raise RuntimeError(f"continuous refinement at level {level}: no unperturbed candidate has a positive path "
                           f"remainder, so the Dc/R band is undefined")
    q = {"dcr_lo": min(dcr), "dcr_hi": max(dcr)}
    for key, values in (("slope_Dc", [r[1] for r in baseline]), ("slope_R", [r[2] for r in baseline])):
        q[key], zeros = loglog_slope(taus, values, f"{key} at level {level}")
        for tau, value in zeros:
            print(f"  log-log fit of {key} at level {level}: tau={tau} left out, value {value}", flush=True)
    for name in REGIMES:
        q[f"{name}_lo"], q[f"{name}_hi"] = min(scores[name]), max(scores[name])
    return q


def worst_band_edge_change(per_seed, levels, seeds, band_edge_keys):
    """The largest first-to-last-level change of a normalised-error band edge over the seeds.

    ``per_seed[seed][level]`` maps each quantity to its value; ``levels`` and ``seeds`` are its keys, in order.
    """
    return float(max(abs(per_seed[s][levels[-1]][k] - per_seed[s][levels[0]][k])
                     for k in band_edge_keys for s in seeds))


def compute(settings, results_dir):
    """Run the paired refinement study and write ``results_dir``/linear/continuous/refinement.json; return its path."""
    levels = list(settings["levels"])
    coarse = list(settings["coarse"])
    seeds = list(settings["seeds"])
    n_paths, n_cal = settings["n_paths"], settings["n_calibration_paths"]
    if len(levels) != 3 or levels != sorted(set(levels)):
        raise ValueError(f"need three increasing reference levels, got {levels}")
    bad = [(L, N) for L in levels for N in coarse if L % N] + [L for L in levels if levels[-1] % L]
    if bad:
        raise ValueError(f"every coarse grid must divide every level and every level the finest: {bad}")
    p = dict(model.DEFAULT)
    print("=== reference refinement, pathwise paired, independent calibration ===", flush=True)
    print(f"levels={levels} coarse={coarse} n_calibration_paths={n_cal} "
          f"n_paths={n_paths} seeds={seeds}", flush=True)

    per_seed, calibration = {}, {}
    for seed in seeds:
        rng_a, rng_b = spawn_streams(seed)
        frozen = calibrate(p, coarse, n_cal, rng_a)
        del rng_a
        x0, dW, dNc = draw(p, n_paths, levels[-1], rng_b)
        cands = fixed_candidates(p, dW, dNc, x0, coarse, frozen)
        calibration[seed] = {
            str(N): dict(R=frozen[N]["R"], calibration_unit_Epi=frozen[N]["unit_Epi"],
                         regimes={c["regime"]: dict(target_ratio=c["target_ratio"], eps=c["eps"], Epi=c["Epi"])
                                  for c in cands[N]})
            for N in coarse}
        per_seed[seed] = {L: score_level(p, dW, dNc, x0, L, cands, frozen) for L in levels}
        del cands, dW, dNc
        print(f"  seed {seed} done", flush=True)

    worst_edge = worst_band_edge_change(per_seed, levels, seeds, BAND_EDGE_KEYS)
    print(f"\nlargest change of a normalised-error band edge, {levels[0]} to {levels[-1]}: "
          f"{worst_edge:.10f}")

    payload = dict(
        experiment="thm2_reference_refinement",
        levels=levels, coarse=coarse, n_paths=n_paths,
        n_calibration_paths=n_cal, seeds=seeds,
        calibration={str(s): c for s, c in calibration.items()},
        per_seed={str(s): {str(L): q for L, q in d.items()}
                  for s, d in per_seed.items()},
        band_edge_keys=list(BAND_EDGE_KEYS))
    out = os.path.join(results_dir, RESULT)
    results_io.write_json(out, payload)
    print(f"wrote {out}", flush=True)
    return out
