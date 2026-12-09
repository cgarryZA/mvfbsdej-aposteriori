"""The inventory-control benchmark on worked inputs: the Euler and optimal policies, the exact baseline regret, the
square-completion identity, the bound conditions, the error floor, the frozen-mean rollout and the ensemble statistics."""
import itertools

import numpy as np
import pytest

from mvfbsdej.lqinventory import model
from mvfbsdej.lqinventory import control


def _noise(n, x0):
    """No driving noise for n particles on one step, all starting from x0."""
    return dict(dW=np.zeros((n, 1)), dNc=np.zeros((n, 1)), x0=np.full(n, x0))


def _one_step():
    """Step 1/2, initial states all one, no noise, kappa = eta = 0, QT = QbarT = 2 and the other base coefficients."""
    p = dict(model.DEFAULT, kappa=0.0, eta=0.0, QT=2.0, QbarT=2.0)
    return p, 0.5, _noise(2, 1.0)


def _zero_control(i, x):
    return np.zeros_like(x), (None if i == 1 else np.zeros_like(x)), (None if i == 1 else np.zeros_like(x))


def test_the_euler_policy_and_the_discrete_optimum_are_different_policies():
    """On one step the Euler policy u = -Pi_0 = -1.2 has a roundoff estimator and regret tau W (u + k)^2 = 0.04; the
    optimum u = -1 has regret 0 and, being no Euler solution, estimator 0.16."""
    p, tau, noise = _one_step()
    rc = control.control_riccati(p, 1, tau)
    for t, estimator, regret in ((control.reference(p, 1, tau, noise), 0.0, 0.04), (control.optimal(p, 1, tau, noise, rc), 0.16, 0.0)):
        res = control.residual_moments(p, 1, tau, noise, t)
        assert control.estimator_value([res]) == pytest.approx(estimator, rel=1e-12, abs=1e-28)
        assert control.regret_sq(t["X"], -t["Y"][:, :1] / p["R"], tau, rc) == pytest.approx(regret, rel=1e-12, abs=1e-28)


def test_baseline_B_is_the_average_regret_of_the_euler_policy_over_the_enumerated_noise():
    """Two particles and two steps of 1/4 with sigma = 0, delta = 1/2, nu = 4: the first step has per-step variance
    delta^2 nu tau = 1/4, the compensated jumps +-1 and the initial deviations +-x0_std reproduce the moments the
    quadratic regret needs, so the average over their 16 equally weighted combinations is B."""
    p = dict(model.DEFAULT, sigma=0.0, delta=0.5, nu=4.0)
    tau = 0.25
    rc = control.control_riccati(p, 2, tau)
    regrets = []
    for d0, d1, j0, j1 in itertools.product((-1.0, 1.0), repeat=4):
        noise = dict(dW=np.zeros((2, 2)), dNc=np.array([[j0, 0.0], [j1, 0.0]]),
                     x0=p["m0"] + p["x0_std"] * np.array([d0, d1]))
        ref = control.reference(p, 2, tau, noise)
        regrets.append(control.regret_sq(ref["X"], -ref["Y"][:, :2] / p["R"], tau, rc))
    assert control.baseline_B(p, 2, tau, 2) == pytest.approx(np.mean(regrets), rel=1e-12)


def test_square_completion_regret_equals_the_paired_cost_difference():
    """On the one-step example the zero control costs 2.4 and the optimal control 1.4, a difference of exactly 1, which
    is also its square-completion regret tau Wbar (0 + kbar)^2 = 1/2 * 2 * 1."""
    p, tau, noise = _one_step()
    rc = control.control_riccati(p, 1, tau)
    X, _, _, _ = control.closed_loop(p, 1, tau, noise, _zero_control)
    opt = control.optimal(p, 1, tau, noise, rc)
    cost = lambda x, u: model.control_cost(p, x, u, tau).mean()
    assert cost(X, np.zeros((2, 1))) == pytest.approx(2.4, rel=1e-14)
    assert cost(opt["X"], -opt["Y"][:, :1]) == pytest.approx(1.4, rel=1e-14)
    assert control.regret_sq(X, np.zeros((2, 1)), tau, rc) == pytest.approx(1.0, rel=1e-14)


def test_bound_conditions_include_the_terminal_node_and_the_bound_has_a_cross_term():
    """With QT = 3 on two steps of 0.5, phi_2 = 1 - 0.5 (0.5 + 3) = -0.75 lies outside [0, 1]; base coefficients on the
    same grid hold, with the smallest factor 1 - 0.5 (0.8 + 0.7) = 0.25 at the terminal node of the mean. The bound
    (sqrt(C x) + sqrt(B))^2 = (2 + 3)^2 = 25 for C = 4, x = 1, B = 9 contains the cross term 12."""
    c = control.bound_constants(dict(model.DEFAULT, QT=3.0), 2, 0.5)
    assert c["phi_min"] == -0.75 and not c["conditions_hold"]
    c = control.bound_constants(model.DEFAULT, 2, 0.5)
    assert c["phi_min"] == pytest.approx(0.25, abs=1e-15) and c["conditions_hold"]
    assert control.regret_bound(4.0, 1.0, 9.0) == pytest.approx(25.0, rel=1e-14)


def test_error_in_Z_and_U_cannot_go_below_the_off_diagonal_floor():
    """One half step with QT = 1, QbarT = 3, sigma = 2, delta = 1, nu = 3 and two particles: the reference integrands
    are the matrices [[4, 2], [2, 4]] for Z and [[2, 1], [1, 2]] for U. The best diagonal candidate, 4 and 2 on the
    diagonal, leaves the off-diagonal entries: per-particle squared errors 8/2 = 4 for Z and nu * 2/2 = 3 for U, and
    the time-integrated floor 0.5 * (4 + 3) = 3.5."""
    p = dict(model.DEFAULT, QT=1.0, QbarT=3.0, sigma=2.0, delta=1.0, nu=3.0)
    tau = 0.5
    ref = control.reference(p, 1, tau, _noise(2, 1.0))
    cand = dict(X=ref["X"], Y=ref["Y"], Zd=np.full((2, 1), 4.0), Ud=np.full((2, 1), 2.0))
    err = control.error_moments(p, cand, ref)
    assert err["Z"] == pytest.approx([4.0], rel=1e-14) and err["U"] == pytest.approx([3.0], rel=1e-14)
    parts = control.tuple_error_components([err], tau)
    assert parts["D_Z"] + parts["D_U"] == pytest.approx(3.5, rel=1e-14)


def test_a_supplied_mean_path_drives_the_rollout_and_the_residuals_instead_of_the_empirical_mean():
    """Two particles from 1 and 3 (empirical mean 2) with constant Y = 1, base coefficients, step 1/2, dW = +-1/2 and
    dN = +-1, driven by the supplied mean 0 instead: X_1 = x + 1/2 (-x/2 - 1) + 0.4 dW + 0.3 dN = (0.75, 1.25), where
    the empirical mean would give (0.45, 0.95). Scored with the supplied paths mX = (0, 1/2) and mY = (2, 2),
    rho_X = 0, rho_Y = 1/2 f with f = -0.5 - 0.3 * 2 + x = (-0.1, 1.9) and r_T = 1 - 0.9 (X_1 - 1/2) - 0.35."""
    p, tau = dict(model.DEFAULT), 0.5
    noise = dict(dW=np.array([[0.5], [-0.5]]), dNc=np.array([[1.0], [-1.0]]), x0=np.array([1.0, 3.0]))
    field = lambda i, x: (np.ones_like(x), (None if i == 1 else np.zeros_like(x)), (None if i == 1 else np.zeros_like(x)))
    mX = np.array([0.0, 0.5])
    X, Y, Zd, Ud = control.closed_loop(p, 1, tau, noise, field, mean_path=mX)
    np.testing.assert_allclose(X, [[1.0, 0.75], [3.0, 1.25]], rtol=0, atol=1e-14)
    np.testing.assert_allclose(control.closed_loop(p, 1, tau, noise, field)[0][:, 1], [0.45, 0.95], rtol=0, atol=1e-14)
    res = control.residual_moments(p, 1, tau, noise, dict(X=X, Y=Y, Zd=Zd, Ud=Ud), means=(mX, np.array([2.0, 2.0])))
    assert res["r0"] == 0.0 and res["CX"] == pytest.approx([0.0], abs=1e-28)
    assert res["CY"] == pytest.approx([(0.05 ** 2 + 0.95 ** 2) / 2], rel=1e-12)
    assert res["rT"] == pytest.approx((0.425 ** 2 + 0.025 ** 2) / 2, rel=1e-12)


def _ensemble(r0, rT, CX, CY):
    return dict(r0=r0, rT=rT, CX=np.array(CX, float), CY=np.array(CY, float), rho2=np.zeros(len(CX)))


def test_ensembles_are_averaged_before_the_time_maximum_and_the_bootstrap_resamples_whole_ensembles():
    """Two ensembles whose cumulative residuals peak at different nodes: the node means are CX = (2, 2) and CY = (3, 1),
    so E = mean r0 + mean rT + 2 + 3 = 2 + 1 + 2 + 3 = 8 where the mean of the per-ensemble maxima would give 11;
    D_X likewise takes the maximum of the node means (0, 2, 2). Every bootstrap draw is a list of the original
    ensembles, and the standard error is the sample standard deviation of the statistic over those draws; the
    vectorised summary_se draws the same ensembles."""
    ens = [_ensemble(1.0, 0.0, [4, 0], [0, 2]), _ensemble(3.0, 2.0, [0, 4], [6, 0])]
    assert control.estimator_value(ens) == 8.0
    err = [dict(X=np.array(x, float), Y=np.zeros(3), Z=np.zeros(2), U=np.zeros(2)) for x in ([0, 4, 0], [0, 0, 4])]
    assert control.tuple_error_components(err, 0.5)["D_X"] == 2.0
    draws, values = [], []

    def stat(sample):
        draws.append(sample)
        values.append(control.estimator_value(sample))
        return values[-1]

    se = control.bootstrap_se(ens, stat, n_boot=50)
    assert len(draws) == 50
    assert {tuple(id(e) for e in d) for d in draws} == {tuple(id(ens[j]) for j in pair)
                                                          for pair in itertools.product((0, 1), repeat=2)}
    assert se == pytest.approx(np.std(values, ddof=1), rel=1e-14)
    assert control.summary_se(ens, err, 0.5, 50)[0] == pytest.approx(se, rel=1e-12)
