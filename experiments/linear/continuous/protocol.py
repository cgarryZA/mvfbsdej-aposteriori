"""The calibrate-then-score protocol of the simulated continuous-time comparison on the linear benchmark.

Calibration (batch A) and scoring (batch B) streams from one root seed, the increment draw, and the all-mode
perturbation targets with amplitudes frozen on batch A. Used by ``simulated`` and ``refinement``; the continuous error
and path remainder they score with are mvfbsdej.linear.continuous.
"""
import math

import numpy as np

from mvfbsdej.linear import model
from mvfbsdej.linear.model import build_discrete, estimators
from mvfbsdej.linear.continuous import coarsen, exact_remainder
from ...common.seeds import calibration_rng

COARSE_GRIDS = (15, 30, 60, 120, 240)
REFERENCE_LEVELS = (960, 1920, 3840)

ESTIMATOR_TARGET = 10.0
TARGETS = (("remainder", 0.0), ("balanced", 1.0), ("estimator", ESTIMATOR_TARGET))


def loglog_slope(taus, y, what):
    """(slope, excluded): the log-log slope of the squared quantity y against the grid spacings taus over the points
    with y > 0, and the (tau, y) pairs with y = 0, which have no logarithm and are left out of the fit.

    Raises ValueError naming what when a spacing is not finite and positive, when a y is not finite or is negative,
    or when the points with y > 0 have fewer than three distinct spacings."""
    taus, y = np.asarray(taus, dtype=float), np.asarray(y, dtype=float)
    if taus.shape != y.shape or not (np.isfinite(taus) & (taus > 0.0)).all():
        raise ValueError(f"{what}: grid spacings {taus.tolist()} are not finite and positive, one per value")
    if not (np.isfinite(y) & (y >= 0.0)).all():
        raise ValueError(f"{what}: values {y.tolist()} are not finite and nonnegative")
    used = y > 0.0
    if len(set(taus[used].tolist())) < 3:
        raise ValueError(f"{what}: the log-log fit needs positive values at three distinct grid spacings, got "
                         f"{sorted(set(taus[used].tolist()))} of {taus.tolist()}")
    excluded = [(float(t), float(v)) for t, v in zip(taus[~used], y[~used])]
    return float(np.polyfit(np.log(taus[used]), np.log(y[used]), 1)[0]), excluded


def perturbed_tuple(coarse, eps, N, tau):
    """Candidate at amplitude eps: the base all-mode perturbation of the coarse tuple, M from its Brownian increments."""
    Xh, Yh, Zh, Uh, Mh = model.perturb(coarse, "all", eps, N, tau)
    return dict(X=Xh, Y=Yh, Z=Zh, U=Uh, M=Mh)


def spawn_streams(seed):
    """Independent calibration (A) and scoring (B) generators from one root seed: the calibration stream of every
    closed-form study (seeds.calibration_rng) and the second child of the same root."""
    return calibration_rng(seed), np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])


def draw(p, n_paths, steps, rng):
    """Initial data and Brownian / compensated-Poisson increments on a grid with `steps` cells, as (x0, dW, dNc).

    The initial state is drawn first, so that runs at different reference levels with the same path count share
    their initial states. This is not the order of model.draw_driving, which draws x0 last; the saved results depend
    on the order here."""
    tau = p["T"] / steps
    x0 = p["x0_mean"] + p["x0_std"] * rng.normal(size=n_paths)
    dW = rng.normal(0.0, np.sqrt(tau), size=(n_paths, steps))
    dNc = rng.poisson(p["nu1"] * tau, size=(n_paths, steps)).astype(float) - p["nu1"] * tau
    return x0, dW, dNc


def frozen_amplitude(unit_Epi, R, target):
    """Amplitude at which the estimator, quadratic in the amplitude, equals target * R on the calibration batch."""
    if target == 0.0:
        return 0.0
    for name, v in (("calibration estimator at unit amplitude", unit_Epi), ("remainder", R)):
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} is {v!r}; it must be finite and positive to calibrate")
    return float(math.sqrt(target * R / unit_Epi))


def calibrate(p, coarse_grids, n_paths, rng):
    """Frozen amplitudes per coarse grid from the calibration batch A alone.

    Returns:
        {N: {"unit_Epi", "R", "eps": {regime: amplitude}}}, with R the exact population remainder.
    """
    steps = math.lcm(*coarse_grids)
    x0, dW, dNc = draw(p, n_paths, steps, rng)
    out = {}
    for N in coarse_grids:
        tau = p["T"] / N
        dW_c, dNc_c = coarsen(dW, dNc, steps // N)
        coarse = build_discrete(p, N, tau, dW_c, dNc_c, x0)
        unit = perturbed_tuple(coarse, 1.0, N, tau)
        unit_Epi, _ = estimators(p, coarse, unit["X"], unit["Y"], unit["Z"], unit["U"],
                                 unit["M"], N, tau)
        R = exact_remainder(p, N)
        out[N] = dict(unit_Epi=float(unit_Epi), R=R,
                      eps={name: frozen_amplitude(float(unit_Epi), R, target)
                           for name, target in TARGETS})
    return out


def candidates(p, coarse, N, tau, frozen):
    """Yield the three scoring-batch candidates at the frozen amplitudes `frozen` of one grid, each with its estimator.

    The candidates are built one at a time, in TARGETS order, as the iterator is consumed.
    """
    for name, target in TARGETS:
        eps = frozen["eps"][name]
        cand = perturbed_tuple(coarse, eps, N, tau)
        Epi, _ = estimators(p, coarse, cand["X"], cand["Y"], cand["Z"], cand["U"],
                            cand["M"], N, tau)
        yield dict(regime=name, target_ratio=target, eps=float(eps), tuple=cand, Epi=float(Epi))
