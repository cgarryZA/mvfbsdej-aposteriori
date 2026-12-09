"""The numerical state-nonlinear reference on small worked examples: the affine solution, the projections of a
quadratic field, the Poisson truncation, comparison on a common time grid, the conditional moments of the
reconstructed martingale and the shapes of the driving arrays."""
import numpy as np
import pytest
from scipy.stats import poisson

from mvfbsdej import state_nonlinear as SN
from experiments.state_nonlinear import reference_validation as RV
from mvfbsdej.methods import tabulated_euler as TE


def test_affine_family_reproduces_the_exact_solution_with_the_realised_grid_spacing():
    """N = 2, tau = 1/2, L = 1, requested dx = 0.6, sigma = 1/4, h = 3/4: the grid has three intervals of width
    2/3 (not 0.6), on which v(x) = x has slope 1. Y = X, Z = 1/4, U = 3/4 and M = 0 off the grid and along two
    prescribed paths."""
    p = dict(SN.DEFAULT, family="linear", sig0=0.25, h0=0.75)
    cfg = TE.ReferenceConfig(dx=0.6, L=1.0, Q=16, tail_tol=1e-14, root_tol=1e-12)
    ref = TE.build_reference(p, 2, 0.5, cfg, family=SN.family(p))
    assert ref.x.size == 4
    assert [s["lipschitz_estimate"] for s in ref.diagnostics["steps"]] == pytest.approx([1.0, 1.0], abs=1e-12)
    xs = np.array([-1.7, -0.9, -0.1234, 0.31, 0.77, 1.4])
    for i in range(3):
        np.testing.assert_allclose(ref.fields[i](xs), xs, rtol=0, atol=1e-11)
    for i in range(2):
        np.testing.assert_allclose(ref.zfields[i](xs), 0.25, rtol=0, atol=1e-11)
        np.testing.assert_allclose(ref.ufields[i](xs), 0.75, rtol=0, atol=1e-11)
    sim = ref.simulate(np.array([[1.0, -1.0], [0.5, 0.25]]), np.array([[-0.5, 0.5], [1.5, -0.5]]),
                       np.array([0.5, -0.25]))
    np.testing.assert_allclose(sim["Y"], sim["X"], rtol=0, atol=1e-11)
    np.testing.assert_allclose(sim["Z"], 0.25, rtol=0, atol=1e-11)
    np.testing.assert_allclose(sim["U"], 0.75, rtol=0, atol=1e-11)
    np.testing.assert_allclose(sim["M"], 0.0, rtol=0, atol=1e-11)


def test_the_analytic_check_compares_z_with_sigma_and_u_with_the_jump_size():
    """The same affine family with sigma = 0.3 and h = 0.8, unequal and neither 1/2: the solver returns Z = 0.3 and
    U = 0.8, so both deviations are at round-off. A check against a fixed 1/2 would report 0.2 and 0.3, and one with
    sigma and h exchanged 0.5 for both."""
    p = dict(SN.DEFAULT, sig0=0.3, h0=0.8)
    cfg = TE.ReferenceConfig(dx=0.6, L=1.0, Q=16, tail_tol=1e-14, root_tol=1e-12)
    dev = RV.analytic_linear_deviations(p, 2, 0.5, cfg, np.array([-1.7, -0.1234, 0.77, 1.4]),
                                        np.array([[1.0, -1.0], [0.5, 0.25]]), np.array([[-0.5, 0.5], [1.5, -0.5]]),
                                        np.array([0.5, -0.25]))
    assert set(dev) == set(RV.ANALYTIC)
    assert max(dev.values()) < 1e-11



def test_projection_weights_give_H_Z_and_U_of_a_quadratic_field():
    """At tau = 1/4, lambda = 2, sigma = 1/2 and h = 3/4 the next field v(x) = x^2 gives H(s) = s^2 + 11/32,
    Z(s) = s and U(s) = 3 s / 2 + 9 / 16."""
    p = dict(SN.DEFAULT, sig0=0.5, h0=0.75, nu1=2.0)
    quad = TE.Quadrature(p, 0.25, TE.ReferenceConfig(dx=0.005, L=12.0, Q=8, tail_tol=1e-14, root_tol=1e-12))
    H, Z, U = quad.H_Z_U(lambda q: q ** 2, np.array([0.0, 1.0]))
    np.testing.assert_allclose(H, [11 / 32, 1 + 11 / 32], rtol=0, atol=1e-12)
    np.testing.assert_allclose(Z, [0.0, 1.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(U, [9 / 16, 3 / 2 + 9 / 16], rtol=0, atol=1e-12)


def test_poisson_tail_is_the_full_weighted_tail_and_the_cap_is_enforced():
    with pytest.raises(ValueError, match="Poisson weighted tail .* at the cap 0 is not below"):
        TE.poisson_terms(0.025, 1e-14, cap=0)        # the weighted tail at K = 0 is 0.1003...
    k, _, tail, omitted = TE.poisson_terms(2.5, 1e-8)
    K = int(k[-1])
    j = np.arange(K + 1, 400)
    pmf = poisson.pmf(j, 2.5)
    assert tail == pytest.approx(((1 + j) ** 2 * pmf).sum(), rel=1e-10)
    assert omitted == pytest.approx(pmf.sum(), rel=1e-10)
    assert TE.poisson_terms(2.5, 1e-8, cap=K)[0][-1] == K
    with pytest.raises(ValueError, match=f"at the cap {K - 1} is not below"):
        TE.poisson_terms(2.5, 1e-8, cap=K - 1)


def test_fields_are_compared_only_on_the_same_time_grid():
    def build(n, tau, dx=0.6):
        cfg = TE.ReferenceConfig(dx=dx, L=1.0, Q=16, tail_tol=1e-14, root_tol=1e-12)
        return TE.build_reference(dict(SN.DEFAULT), n, tau, cfg, family=SN.family(SN.DEFAULT))
    coarse, fine, short = build(2, 0.5), build(4, 0.25), build(2, 0.25)
    xs = np.array([0.0, 0.5])
    for a, b in ((coarse, fine), (fine, coarse), (coarse, short), (short, coarse)):
        with pytest.raises(ValueError, match="different time grids"):
            RV.compare_fields(a, b, xs)
    other = build(2, 0.5, dx=0.5)
    sup_v = max(float(np.max(np.abs(coarse.fields[i](xs) - other.fields[i](xs)))) for i in range(3))
    assert 0 < sup_v == RV.compare_fields(coarse, other, xs)["sup_v"]
    assert RV.compare_fields(coarse, coarse, xs) == dict(sup_v=0.0, sup_z=0.0, sup_u=0.0)


def test_martingale_is_centred_and_orthogonal_conditionally_on_each_initial_state():
    """N = 1 from x = -1 and x = +1 separately, on an independent quadrature of the one-step increments: the
    conditional mean of dM and its products with dW and dN are zero and its second moment is not. A bias
    proportional to the initial state averages to zero over the two states but moves each conditional mean."""
    cfg = TE.ReferenceConfig(dx=0.05, L=10.0, Q=64, tail_tol=1e-14, root_tol=1e-12)
    ref = TE.build_reference(dict(SN.DEFAULT), 1, 1.0, cfg, family=SN.family(SN.DEFAULT))
    nodes, w = np.polynomial.hermite_e.hermegauss(40)
    k = np.arange(40)
    weight = (w[None, :] / np.sqrt(2 * np.pi) * poisson.pmf(k, 1.0)[:, None]).ravel()
    dW = np.broadcast_to(nodes[None, :], (40, 40)).ravel()[:, None]
    dNc = np.broadcast_to((k - 1.0)[:, None], (40, 40)).ravel()[:, None]
    for x in (-1.0, 1.0):
        dM = np.diff(ref.simulate(dW, dNc, np.full(dW.shape[0], x))["M"], axis=1)
        assert abs(weight @ dM) < 1e-11 and abs(weight @ (dM * dW)) < 1e-11 and abs(weight @ (dM * dNc)) < 1e-11
        assert weight @ dM ** 2 > 1e-3


def test_driving_arrays_must_match_the_initial_states_and_the_reference_steps_before_any_path_is_advanced():
    """A one-step reference with two initial states and two-by-two arrays, which NumPy can broadcast, is refused
    at entry; two one-step arrays give a history with an initial and a terminal node."""
    cfg = TE.ReferenceConfig(dx=0.5, L=4.0, Q=8, tail_tol=1e-14, root_tol=1e-12)
    ref = TE.build_reference(dict(SN.DEFAULT), 1, 1.0, cfg, family=SN.family(SN.DEFAULT))
    x0, ok, wrong = np.array([-1.0, 1.0]), np.zeros((2, 1)), np.zeros((2, 2))
    sim = ref.simulate(ok, ok, x0)
    assert [sim[k].shape for k in ("X", "Y", "Z", "U", "M")] == [(2, 2), (2, 2), (2, 1), (2, 1), (2, 2)]
    for dW, dNc, x, match in ((wrong, wrong, x0, "dW has shape"), (ok, wrong, x0, "dNc has shape"),
                              (np.zeros((3, 1)), np.zeros((3, 1)), x0, "dW has shape"),
                              (ok, ok, x0[:, None], "x0 has shape"), (ok, ok, np.array([0.0]), "dW has shape")):
        with pytest.raises(ValueError, match=match):
            ref.simulate(dW, dNc, x)
