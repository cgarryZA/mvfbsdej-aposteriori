"""Solver inputs that are refused with an error: a zero jump intensity where a target divides by it, an unknown LSMC
basis and pilot samples without pilot statistics; and the full-law fixed point at a large mean."""
import numpy as np
import pytest

from mvfbsdej import fulllaw
from mvfbsdej.linear import model
from mvfbsdej.methods import lsmc, split_sample
from mvfbsdej.methods import tabulated_euler as TE
from mvfbsdej import state_nonlinear as SN


def _cloud(p, N=4, n=16):
    tau = p["T"] / N
    dW, dNc, x0 = model.draw_driving(p, N, tau, n, np.random.default_rng(0))
    X, m = lsmc.forward(lsmc.Fields.zero(N), p, tau, x0, dW, dNc)
    return X, m, tau, dW, dNc


def test_the_lsmc_regression_refuses_a_zero_jump_intensity_whose_U_target_divides_by_it():
    p = dict(model.DEFAULT, nu1=0.0)
    X, m, tau, dW, dNc = _cloud(p)
    with pytest.raises(ValueError, match="positive jump intensity nu1, got 0.0"):
        lsmc.backward(X, m, p, tau, dW, dNc, "LIN", 0.0, n_fit=X.shape[0])


@pytest.mark.parametrize("call", [lambda: lsmc.design(np.zeros(3), 0.0, 1.0, "lin"),
                                  lambda: lsmc.to_raw(np.zeros(2), 0.0, 1.0, "QUAD")])
def test_an_unknown_lsmc_basis_is_refused_rather_than_read_as_the_quadratic_one(call):
    with pytest.raises(ValueError, match="unknown LSMC basis"):
        call()


def test_the_reference_quadrature_refuses_a_zero_jump_intensity():
    """lambda tau = 0 would give the Poisson weight exp(0 log 0) = nan and a U projection divided by zero."""
    cfg = TE.ReferenceConfig(dx=0.5, L=2.0, Q=4, tail_tol=1e-12, root_tol=1e-10)
    with pytest.raises(ValueError, match="must be positive, got 0.0"):
        TE.Quadrature(dict(SN.DEFAULT, nu1=0.0), 0.25, cfg)


def test_pilot_samples_without_pilot_statistics_are_refused():
    ev = split_sample.Evaluation(pilot_stats=None, rollout=None, score_E=None, true_D=None)
    md = split_sample.ModelData(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros(1), 1, 1.0, {})
    with pytest.raises(ValueError, match="pilot samples were given, but the evaluation has no pilot_stats"):
        split_sample.score_candidate(ev, None, md, md, None)


def test_the_full_law_fixed_point_converges_for_a_large_mean_at_the_same_relative_precision():
    """With x0_mean = 50 the mean path is of size 50, so its recurrence residual cannot reach the absolute 1e-15
    in float64; the tolerance scales with the solution and stays 1e-15 at the base parameters."""
    M = 40
    *_, diag = fulllaw.solve_deterministic(dict(fulllaw.DEFAULT, x0_mean=50.0), M, 1.0 / M)
    assert diag["eq_tol"] == pytest.approx(50e-15) and diag["eq_resid"] < diag["eq_tol"]
    *_, diag = fulllaw.solve_deterministic(dict(fulllaw.DEFAULT), M, 1.0 / M)
    assert diag["eq_tol"] == 1e-15
