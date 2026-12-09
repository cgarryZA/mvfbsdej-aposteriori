"""The LQ inventory benchmark on small prescribed inputs: one Riccati step, the error components of a tuple, the exact
reference against the discrete equations, the residuals against the bundled estimator and the reference storage."""
import numpy as np

from mvfbsdej.linear.model import perturb
from mvfbsdej.lqinventory import model

TAU = 0.25
DW = np.array([[0.25, -0.5], [-0.25, 0.75]])
DNC = np.array([[-0.75, 0.25], [1.25, -0.75]])
X0 = np.array([0.0, 1.0])
P3 = dict(model.DEFAULT, nu=3.0)


def _exact():
    """The exact tuple of base coefficients and jump intensity 3 on two paths and two steps of 1/4."""
    return model.build_reference(P3, 2, TAU, DW, DNC, X0)


def test_one_riccati_step_from_the_displayed_equations():
    """Step 1/4, kappa = eta = 1, R = 2, Q = 3, Qbar = 1, QT = 2, QbarT = 1 and initial mean 2: P_0 = (2 * 3/4 + 3/4) /
    (1 + 1/4 + 1/4) = 3/2, Pi_0 = (1/2 + 1/4) / (1 + 1/2 + 1/8) = 6/13 and m_1 = 2 (1 - (2 + 3/13) / 4) = 23/26."""
    p = dict(model.DEFAULT, kappa=1.0, eta=1.0, R=2.0, Q=3.0, Qbar=1.0, QT=2.0, QbarT=1.0, m0=2.0)
    P, Pi, m = model.disc_riccati(p, 1, TAU)
    np.testing.assert_allclose([P[0], Pi[0], m[1]], [3 / 2, 6 / 13, 23 / 26], rtol=1e-14)
    assert (P[1], Pi[1], m[0]) == (2.0, 1.0, 2.0)


def test_error_components_take_time_maxima_after_averaging_and_weight_u_by_the_jump_intensity():
    """Two paths, zero reference, step 1/4 and intensity 3. X peaks at different nodes on the two paths, so the maximum
    of the mean square is 2 (the mean of the pathwise maxima would be 4); the martingale peaks early, so only its
    terminal value 2 enters: (D_X, D_Y, D_Z, D_U, D_M) = (2, 1, 1/4 * 2, 1/4 * 3 * 4, 4) with total 10.5."""
    zero = dict(X=np.zeros((2, 3)), Y=np.zeros((2, 3)), Z=np.zeros((2, 2)), U=np.zeros((2, 2)))
    X = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
    Y = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    Z = np.array([[2.0, 0.0], [0.0, 0.0]])
    U = np.array([[0.0, 2.0], [0.0, -2.0]])
    M = np.array([[0.0, 8.0, 2.0], [0.0, -8.0, -2.0]])
    parts = model.true_error(P3, zero, X, Y, Z, U, M, 2, TAU, components=True)
    assert parts == dict(D_X=2.0, D_Y=1.0, D_Z=0.5, D_U=3.0, D_M=4.0)
    assert model.true_error(P3, zero, X, Y, Z, U, M, 2, TAU) == 10.5


def test_the_exact_reference_satisfies_all_six_residual_equations():
    """Scored under its own mean paths on prescribed Brownian and compensated jump increments, the exact tuple has
    every forward, backward, initial, terminal and cumulative residual equal to zero."""
    ex = _exact()
    residuals = model.residuals(P3, ex["X"], ex["Y"], ex["Z"], ex["U"], np.zeros((2, 3)), 2, TAU, dW=DW, dNc=DNC,
                             xi0=X0, mhat=ex["m"], yhat=ex["Pi"] * ex["m"])
    assert len(residuals) == 6
    for r in residuals:
        np.testing.assert_allclose(r, 0.0, rtol=0, atol=1e-14)


def _engine_model(p, yhat):
    """The inventory equations as a model of the bundled estimator: dX = (-kappa X - eta E X - Y/R) dt + sigma dW
    + delta dN~, driver f = -kappa Y - eta E Y + Q (X - E X) + Qbar E X and terminal value QT (X_T - E X_T) + QbarT E X_T,
    with E Y the supplied path yhat."""
    from fbsdej_certify.estimator import Model
    kap, eta, R = p["kappa"], p["eta"], p["R"]
    full = lambda X, N, v: np.full((X.shape[0], N), v)
    return Model(
        name="lqinventory",
        b=lambda X, Y, Z, U, m, N: -kap * X[:, :N] - eta * m[None, :N] - Y[:, :N] / R,
        sigma=lambda X, Y, Z, U, m, N: full(X, N, p["sigma"]),
        h=lambda X, Y, Z, U, m, N: full(X, N, p["delta"]),
        f=lambda X, Y, Z, U, m, N: (-kap * Y[:, :N] - eta * yhat[None, :N] + p["Q"] * (X[:, :N] - m[None, :N])
                                    + p["Qbar"] * m[None, :N]),
        g=lambda XN, mN: p["QT"] * (XN - mN) + p["QbarT"] * mN)


def test_nonzero_residuals_equal_the_bundled_estimators_generic_residuals():
    """The exact tuple of the previous case perturbed in every channel, the martingale included, with both supplied law
    paths and the initial condition shifted: all six arrays of model.residuals are nonzero and equal those of the bundled
    estimator on the same inputs."""
    from fbsdej_certify import estimator as EST
    ex = _exact()
    Xh, Yh, Zh, Uh, Mh = perturb(ex, "all", 0.05, 2, TAU)
    mhat = ex["m"] + np.array([0.05, -0.03, 0.02])
    yhat = ex["Pi"] * ex["m"] + np.array([-0.02, 0.04, 0.01])
    xi0 = X0 + np.array([0.01, -0.02])
    ours = model.residuals(P3, Xh, Yh, Zh, Uh, Mh, 2, TAU, dW=DW, dNc=DNC, xi0=xi0, mhat=mhat, yhat=yhat)
    engine = EST.residuals(_engine_model(P3, yhat), Xh, Yh, Zh, Uh, Mh, DW, DNC, TAU, 2, xi0, mhat)
    for name, a, b in zip(("rhoX", "rhoY", "rX0", "rYT", "CX", "CY"), ours, engine):
        assert np.abs(b).max() > 1e-2, name
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-14, err_msg=name)


def test_deterministic_integrands_share_storage_and_a_perturbed_candidate_is_a_copy():
    """Z and U of the reference are read-only views of one vector each; a perturbed candidate owns its storage, so
    changing it leaves the reference intact."""
    ex = _exact()
    for k in ("Z", "U"):
        assert ex[k].strides[0] == 0 and not ex[k].flags.writeable
    before = ex["Z"].copy()
    Zh = perturb(ex, "Z", 0.2, 2, TAU)[2]
    assert Zh.flags.writeable and not np.array_equal(Zh, before)
    Zh[:] = 7.0
    assert np.array_equal(ex["Z"], before)
