"""Exact population error and remainder of the unperturbed tuple in the continuous-time comparison."""
import math

import numpy as np
import pytest

from experiments.linear.continuous import exact
from mvfbsdej.linear import model
from mvfbsdej.linear.continuous import exact_remainder, exact_unperturbed_row

P = dict(model.DEFAULT)
Q = 1.0 / 8.0


def _kernel_distance(N, i, s):
    """E|X_i^pi - X_{t_i+s}|^2 from the noise kernels, by Gauss-Legendre quadrature on each past cell."""
    tau = 1.0 / N
    a = 1.0 - tau
    nodes, weights = np.polynomial.legendre.leggauss(32)
    u = 0.5 * tau * (nodes + 1.0)
    w = 0.5 * tau * weights
    total = (a ** i - math.exp(-(i * tau + s))) ** 2
    for j in range(i):
        total += Q * float(np.sum(w * (a ** j - np.exp(-(j * tau + u + s))) ** 2))
    return total + 0.5 * Q * (1.0 - math.exp(-2.0 * s))


@pytest.mark.parametrize("N", [1, 4])
def test_cell_and_terminal_errors_follow_the_noise_kernels_and_add_to_the_total(N):
    tau = 1.0 / N
    cell = 2.0 * max(max(_kernel_distance(N, i, 0.0), _kernel_distance(N, i, tau)) for i in range(N))
    terminal = 2.0 * _kernel_distance(N, N, 0.0)
    r = exact_unperturbed_row(P, N)
    assert r["max_cell_xy_error"] == pytest.approx(cell, rel=1e-11, abs=1e-14)
    assert r["terminal_xy_error"] == pytest.approx(terminal, rel=1e-9, abs=1e-14)
    assert r["Dc_population"] == pytest.approx(cell + terminal, rel=1e-9, abs=1e-14)


def test_terminal_error_is_accurate_on_a_fine_grid():
    """At N = 10^4 the terminal error is about 9e-10, far below the second moments it is a difference of. The kernel
    sum is accurate to a few 1e-9 relative here; a difference of separately propagated moments is off by 6e-4."""
    N = 10_000
    expected = 2.0 * _kernel_distance(N, N, 0.0)
    assert exact_unperturbed_row(P, N)["terminal_xy_error"] == pytest.approx(expected, rel=1e-7, abs=0.0)


def test_remainder_is_the_largest_cell_displacement_of_the_continuous_state():
    """With Y = X and Z = U = 1/4 constant, R(tau) = 2 max over the cells [t_i, t_i + tau] and 0 < s <= tau of
    E|X_{t_i+s} - X_{t_i}|^2 for dX = -X dt + dL, E X_0^2 = x0_mean^2 + x0_std^2 and L of variance rate
    q = (sig0/2)^2 + nu1 (h0/2)^2. From X_t = e^{-t} X_0 + int_0^t e^{-(t-u)} dL_u the displacement has second moment
    (e^{-t} - e^{-r})^2 E X_0^2 + q int_0^r (e^{-(t-u)} - e^{-(r-u)})^2 du + q int_r^t e^{-2(t-u)} du, integrated
    here by Gauss--Legendre and maximised over a grid of s in every cell."""
    q = (P["sig0"] / 2) ** 2 + P["nu1"] * (P["h0"] / 2) ** 2
    m2 = P["x0_mean"] ** 2 + P["x0_std"] ** 2
    nodes, weights = np.polynomial.legendre.leggauss(40)

    def integral(f, a, b):
        return 0.5 * (b - a) * float(np.sum(weights * f(0.5 * (b - a) * nodes + 0.5 * (a + b))))

    N = 3
    tau = P["T"] / N
    worst = 0.0
    for i in range(N):
        r = i * tau
        for s in np.linspace(0.0, tau, 41)[1:]:
            t = r + s
            d = ((math.exp(-t) - math.exp(-r)) ** 2 * m2
                 + q * (integral(lambda u: (np.exp(-(t - u)) - np.exp(-(r - u))) ** 2, 0.0, r))
                 + q * integral(lambda u: np.exp(-2.0 * (t - u)), r, t))
            worst = max(worst, d)
    assert exact_remainder(P, N) == pytest.approx(2.0 * worst, rel=1e-12)


@pytest.mark.parametrize("N", [0, 1.5, True])
def test_invalid_grids_are_rejected(N):
    with pytest.raises(ValueError, match="N must be a positive integer"):
        exact_remainder(P, N)
    with pytest.raises(ValueError, match="N must be a positive integer"):
        exact_unperturbed_row(P, N)


@pytest.mark.parametrize("params, message", [
    (dict(P, sig0=0.0), "changed: .*sig0"),
    ({k: v for k, v in P.items() if k != "c_bar"}, "missing .*c_bar"),
    (dict(P, extra=1.0), "unexpected .*extra")], ids=["changed", "missing", "extra"])
def test_parameters_other_than_the_base_vector_are_rejected(params, message):
    with pytest.raises(ValueError, match=message):
        exact_remainder(params, 15)
    with pytest.raises(ValueError, match=message):
        exact_unperturbed_row(params, 15)


@pytest.mark.parametrize("grids, message", [([], "grids must be positive integers"), ([15, 15], "duplicate grids")])
def test_producer_rejects_an_empty_or_repeated_grid_list(grids, message):
    with pytest.raises(ValueError, match=message):
        exact.build_payload(grids)
