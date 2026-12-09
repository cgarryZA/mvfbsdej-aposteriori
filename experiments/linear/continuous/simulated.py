"""Simulated continuous-time comparison on the linear benchmark: independently calibrated perturbation targets scored against a fine Euler reference.

Perturbation amplitudes are calibrated on batch A, frozen, and scored on an independent batch B. The normalising
remainder is the exact population value. ``compute(PAPER, results_dir)`` writes one result file per entry of
``PAPER["runs"]``: the main comparison with a 960-step reference and three runs at reference levels 960, 1920 and
3840.

Every run uses root seed 0 and the streams of ``protocol.spawn_streams``. The three reference-level runs
have the same path counts, so they share calibration batch A, and with it the frozen amplitudes, and the initial
states of scoring batch B. Each draws its scoring increments directly on its own reference grid, so the scoring
increments of different levels are not nested; the pathwise-paired comparison across levels is
``refinement``, whose seed-0 scoring batch is that of the 3840 run.
"""
import math
import os
import time

import numpy as np

from .protocol import (
    COARSE_GRIDS, REFERENCE_LEVELS, TARGETS, calibrate, candidates, draw, loglog_slope, perturbed_tuple,
    spawn_streams)
from ...common import results_io
from ...common.reporting import require_conditions
from mvfbsdej.linear import model
from mvfbsdej.linear.continuous import coarsen, continuous_error, path_remainder
from mvfbsdej.linear.model import build_discrete, estimators

PAPER = {
    "coarse": list(COARSE_GRIDS),
    "eps": 0.05,
    "seed": 0,
    "runs": {
        "linear/continuous/main.json": {
            "m_fine": 960, "n_paths": 120000, "n_calibration_paths": 120000},
        **{
            f"linear/continuous/fine{level}.json": dict(m_fine=level, n_paths=60000, n_calibration_paths=60000)
            for level in REFERENCE_LEVELS
        },
    },
}

# One result file per comparison.
RESULTS = tuple(PAPER["runs"])

# Dc and R are squared quantities of order tau on the affine benchmark (the paper's proposition "Path regularity of the
# affine benchmarks"), so their log-log slopes
# against tau are near one. The run is accepted when both proxy slopes lie in this interval; its width is an empirical
# allowance for five pre-asymptotic grids, not a derived bound.
SLOPE_BAND = (0.7, 1.3)


def regime_row(cand, Dc, R_proxy, N, tau, frozen):
    """One scored cell with the exact remainder R; its achieved ratio is Epi/R and its normalised error Dc/(Epi+R)."""
    return dict(regime=cand["regime"], N=N, tau=tau,
                target_ratio=cand["target_ratio"], eps=cand["eps"],
                calibration_unit_Epi=frozen["unit_Epi"],
                Epi=cand["Epi"], R=frozen["R"], R_proxy=R_proxy, Dc=Dc)


def run(coarse_grids, m_fine, n_paths, n_cal, eps, seed):
    """(payload, conditions) of one comparison: calibration on n_cal paths, scoring on n_paths paths against an
    m_fine-step reference. conditions are the acceptance conditions (name, observed, requirement, holds) behind the
    verdict.

    Args:
        eps: the amplitude of the perturbed candidate in the per-grid rows, whose largest Dc_pert/(Epi + R) is
            reported as the upper-comparison diagnostic. The acceptance conditions use only the two proxy slopes.
    """
    p = dict(model.DEFAULT)
    T, nu1 = p["T"], p["nu1"]
    Mf = m_fine
    tau_f = T / Mf

    bad = [N for N in coarse_grids if Mf % N]
    if bad:
        raise ValueError(
            f"coarse grids {bad} do not divide m_fine={Mf}; coarsening requires "
            f"m_fine to be an integer multiple of each coarse grid")
    if len(coarse_grids) < 3:
        raise ValueError(
            f"need at least 3 valid coarse grids for the slope fit; got "
            f"{len(coarse_grids)} ({coarse_grids})")

    print("=== continuous-time comparison: independent calibration, exact remainder ===",
          flush=True)
    print(f"started {time.strftime('%H:%M:%S')}  m_fine={Mf} coarse={coarse_grids} "
          f"n_calibration_paths={n_cal} n_paths={n_paths} seed={seed}", flush=True)
    t0 = time.time()
    rng_a, rng_b = spawn_streams(seed)
    frozen = calibrate(p, coarse_grids, n_cal, rng_a)
    del rng_a
    for N in coarse_grids:
        print(f"  calibrated N={N:4d}: unit Epi={frozen[N]['unit_Epi']:.6e}  "
              f"R={frozen[N]['R']:.6e}  eps={frozen[N]['eps']}", flush=True)

    x0, dW_f, dNc_f = draw(p, n_paths, Mf, rng_b)
    fine = build_discrete(p, Mf, tau_f, dW_f, dNc_f, x0)

    rows, regimes = [], []
    for N in coarse_grids:
        ratio = Mf // N
        tau = T / N
        R = frozen[N]["R"]
        dW_c, dNc_c = coarsen(dW_f, dNc_f, ratio)
        coarse = build_discrete(p, N, tau, dW_c, dNc_c, x0)
        R_proxy = path_remainder(fine, N, ratio)
        Dc0 = continuous_error(coarse, fine, N, ratio, tau_f, nu1)
        ch = perturbed_tuple(coarse, eps, N, tau)
        Epi, Rpi = estimators(p, coarse, ch["X"], ch["Y"], ch["Z"], ch["U"], ch["M"], N, tau)
        Dc_pert = continuous_error(ch, fine, N, ratio, tau_f, nu1)

        for cand in candidates(p, coarse, N, tau, frozen[N]):
            # The zero-amplitude candidate is the exact coarse solution, whose error is Dc0.
            Dr = Dc0 if cand["eps"] == 0.0 else continuous_error(cand["tuple"], fine, N, ratio, tau_f, nu1)
            regimes.append(regime_row(cand, Dr, R_proxy, N, tau, frozen[N]))
        rows.append(dict(N=N, tau=tau, Dc_proxy=Dc0, R_proxy=R_proxy, R_exact=R,
                         Dc_over_R_proxy=(Dc0 / R_proxy if R_proxy > 0 else None),
                         Epi=Epi, Rpi=Rpi, Dc_pert=Dc_pert))
        print(f"  N={N:4d} tau={tau:.4f}  " + "  ".join(
            f"{r['regime']}: Epi/R={r['Epi'] / r['R']:.6f} Dc/(Epi+R)={r['Dc'] / (r['Epi'] + r['R']):.6f}"
            for r in regimes[-len(TARGETS):]), flush=True)

    taus = np.array([r["tau"] for r in rows])
    slope_Dc, zero_Dc = loglog_slope(taus, [r["Dc_proxy"] for r in rows], "proxy Dc against tau")
    slope_R, zero_R = loglog_slope(taus, [r["R_proxy"] for r in rows], "proxy R against tau")
    for name, zeros in (("Dc_proxy", zero_Dc), ("R_proxy", zero_R)):
        for tau, value in zeros:
            print(f"  log-log fit of {name}: tau={tau} left out, value {value}", flush=True)
    dcr = [r["Dc_over_R_proxy"] for r in rows if r["Dc_over_R_proxy"] is not None]
    if not dcr:
        raise RuntimeError(
            "no finite proxy Dc/R ratios (all coarse intervals had R<=0); cannot "
            "summarise the unperturbed baseline diagnostic")

    by_reg = {n: [r for r in regimes if r["regime"] == n] for n, _ in TARGETS}
    reg_ratio = {n: [r["Epi"] / r["R"] for r in v] for n, v in by_reg.items()}
    print(f"\n[regimes]                 {'regime':<10}{'achieved Epi/R':>26}{'Dc/(Epi+R)':>22}", flush=True)
    for regime, v in by_reg.items():
        er, ds = reg_ratio[regime], [r["Dc"] / (r["Epi"] + r["R"]) for r in v]
        print(f"{'':<26}{regime:<10}"
              f"{'[%.6g, %.6g]' % (min(er), max(er)):>26}"
              f"{'[%.4f, %.4f]' % (min(ds), max(ds)):>22}", flush=True)
    lo, hi = SLOPE_BAND
    conditions = [("proxy slope of Dc against tau", slope_Dc, f"in ({lo}, {hi})", bool(lo < slope_Dc < hi)),
                  ("proxy slope of R against tau", slope_R, f"in ({lo}, {hi})", bool(lo < slope_R < hi))]
    # The fixed-amplitude candidate against the upper comparison: its largest Dc/(Epi + R) and the grid it is on. It
    # is reported, not gated: no bound on the constant is derived that a valid measurement could violate.
    worst = max(rows, key=lambda r: r["Dc_pert"] / (r["Epi"] + r["R_exact"]))
    upper_ratio = worst["Dc_pert"] / (worst["Epi"] + worst["R_exact"])
    print(f"[upper comparison] largest Dc_pert/(Epi+R) = {upper_ratio:.4f} at N={worst['N']}", flush=True)
    summary = dict(
        slope_Dc_proxy_vs_tau=slope_Dc, slope_R_proxy_vs_tau=slope_R,
        log_fit_excluded=dict(Dc_proxy=[list(z) for z in zero_Dc], R_proxy=[list(z) for z in zero_R]),
        Dc_over_R_proxy_band=[float(min(dcr)), float(max(dcr))],
        Dc_pert_over_Epi_plus_R_max=dict(ratio=float(upper_ratio), N=worst["N"]),
        verdict=("PASS simulated continuous-time comparison: proxy slopes near one"
                 if all(c[3] for c in conditions) else "INSPECT"))
    payload = dict(
        experiment="aposteriori_linear_thm2",
        params=p, m_fine=Mf, coarse=list(coarse_grids), n_paths=n_paths,
        n_calibration_paths=n_cal, calibration_grid=math.lcm(*coarse_grids), eps=eps,
        seed=seed,
        targets=[t for _, t in TARGETS],
        rows=rows, regimes=regimes, summary=summary,
        elapsed_s=round(time.time() - t0, 1))
    return payload, conditions


def compute(settings, results_dir):
    """Run every comparison of ``settings["runs"]`` and write each result file under ``results_dir``.

    A comparison is written only when its acceptance conditions hold; the first one that fails raises
    ``RuntimeError`` naming the comparison, the condition, the observed value and the threshold, and the comparisons
    already written stay.

    Returns:
        The written paths, in the order of ``settings["runs"]``.
    """
    paths = []
    for name, r in settings["runs"].items():
        payload, conditions = run(settings["coarse"], r["m_fine"], r["n_paths"], r["n_calibration_paths"],
                                  settings["eps"], settings["seed"])
        require_conditions(f"continuous-time comparison {name}", conditions)
        out = os.path.join(results_dir, name)
        results_io.write_json(out, payload)
        print(f"verdict: {payload['summary']['verdict']}", flush=True)
        print(f"wrote {out}", flush=True)
        paths.append(out)
    return paths
