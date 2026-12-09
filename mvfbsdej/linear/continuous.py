"""The continuous-time comparison on the base scalar benchmark: the exact population second moments, which need no
simulation, and the continuous error and path remainder of simulated tuples against a fine Euler reference."""
import math
import numbers

import numpy as np

from mvfbsdej.linear.model import DEFAULT

# The formulas below hold at the base parameters of the scalar benchmark only.
BASE = dict(DEFAULT)
# At BASE (beta1 = beta2 = G = 1) the Riccati solution is A = 1, so Y = X, Z = U = A sig0 / (1 + beta1 A) = 1/4 and
# dX = -X dt + (1/4) dW + (1/4) dN~. Q is the variance rate of that noise: (1/4)^2 + nu1 (1/4)^2 = 1/16 + 1/16.
Q = 1.0 / 8.0


def _check(params, N):
    """Reject anything but the complete base parameter vector and a positive integer grid."""
    if isinstance(N, bool) or not isinstance(N, numbers.Integral) or N < 1:
        raise ValueError(f"N must be a positive integer, got {N!r}")
    if set(params) != set(BASE):
        raise ValueError(
            "the exact continuous-time formulas need exactly the base parameters; "
            f"missing {sorted(set(BASE) - set(params))}, unexpected {sorted(set(params) - set(BASE))}")
    changed = {k: params[k] for k in BASE
               if isinstance(params[k], bool) or params[k] != BASE[k]}
    if changed:
        raise ValueError(
            f"the exact continuous-time formulas hold for the base parameters only; changed: {changed}")


def exact_remainder(params, N):
    """Path-regularity remainder R(tau) of the continuous solution on the grid with N steps.

    R(tau) is the modulus of Definition 5.3. The Z and U integrals vanish since Z = U = 1/4, and Y = X, so it
    is twice the largest E|X_t - X_{t_i}|^2 over the cells. For the Ornstein-Uhlenbeck X this is
    (1 - e^{-s})^2 E|X_{t_i}|^2 + Q (1 - e^{-2s}) / 2 at t = t_i + s; E|X_t|^2 decreases from 1 towards Q / 2, so the
    largest value is on the first cell at s = tau, giving R(tau) = 2 (1 - e^{-tau})^2 + Q (1 - e^{-2 tau}).
    """
    _check(params, N)
    tau = BASE["T"] / int(N)
    return 2.0 * math.expm1(-tau) ** 2 - Q * math.expm1(-2.0 * tau)


def _cell_differences(tau):
    """(1 - tau) - exp(-tau) and int_0^tau (1 - e^{-u})^2 du from their Taylor series, without cancellation for small tau.

    The series are -(-1)^k tau^k / k! and (-1)^k (2^k - 2) tau^(k+1) / (k+1)! summed over k >= 2; forty terms reach
    double precision for tau <= 1.
    """
    g = noise = 0.0
    term = -tau                         # (-tau)^k / k! at k = 1
    for k in range(2, 42):
        term *= -tau / k
        g += term
        noise += (2.0 ** k - 2.0) * term * tau / (k + 1)
    return -g, noise


def exact_unperturbed_row(params, N):
    """Continuous-time error of the exact discrete tuple, its remainder and their ratio, from exact second moments.

    With Y = X and Z = U = 1/4, H_i = E|X_i^pi|^2, V_i = E|X_{t_i}|^2 and K_i = E[X_i^pi X_{t_i}] obey linear
    recurrences. On each cell the squared X-distance is a convex quadratic in exp(-s), so its maximum is at an
    endpoint; both endpoints of every cell are evaluated. The terminal distance is propagated directly with the
    cross moment E[(X_i^pi - X_{t_i}) X_{t_i}], so it stays accurate as it vanishes on fine grids.
    """
    _check(params, N)
    N = int(N)
    tau = BASE["T"] / N
    a, b = 1.0 - tau, math.exp(-tau)
    one_minus_b = -math.expm1(-tau)
    one_minus_b2 = -math.expm1(-2.0 * tau)
    d, noise = _cell_differences(tau)
    H = V = K = 1.0
    D, C = 0.0, 0.0                     # D_i = E|X_i^pi - X_{t_i}|^2 and C_i = E[(X_i^pi - X_{t_i}) X_{t_i}]
    cell = 0.0
    for _ in range(N):
        left = H + V - 2.0 * K
        right = H + b * b * V + 0.5 * Q * one_minus_b2 - 2.0 * b * K
        cell = max(cell, left, right)
        D, C = (a * a * D + 2.0 * a * d * C + d * d * V + Q * noise,
                a * b * C + b * d * V + 0.5 * Q * one_minus_b ** 2)
        H, V, K = (a * a * H + Q * tau,
                   b * b * V + 0.5 * Q * one_minus_b2,
                   a * b * K + Q * one_minus_b)
    max_cell, term = 2.0 * cell, 2.0 * D
    R = exact_remainder(params, N)
    Dc = max_cell + term
    for name, v in (("max_cell_xy_error", max_cell), ("terminal_xy_error", term),
                    ("Dc_population", Dc), ("R_population", R)):
        if not math.isfinite(v) or v < 0.0:
            raise ArithmeticError(f"{name} = {v!r} is not finite and nonnegative")
    if not R > 0.0:
        raise ArithmeticError(f"R_population = {R!r} is not positive")
    return dict(N=N, tau=tau, Dc_population=Dc, R_population=R,
                Dc_over_R_population=Dc / R,
                max_cell_xy_error=max_cell, terminal_xy_error=term)


def coarsen(dW_f, dNc_f, ratio):
    """Sum fine increments dW_f, dNc_f into coarse ones over consecutive blocks of ratio increments, which keeps every
    path's total. ValueError unless the two arrays have the same shape, ratio is a positive integer and it divides the
    number of fine increments."""
    n, Mf = dW_f.shape
    if dNc_f.shape != (n, Mf):
        raise ValueError(f"increment arrays differ in shape: dW {dW_f.shape}, dNc {dNc_f.shape}")
    if int(ratio) != ratio or ratio < 1 or Mf % ratio:
        raise ValueError(f"ratio {ratio!r} must be a positive integer dividing the {Mf} fine increments")
    ratio = int(ratio)
    return (dW_f.reshape(n, Mf // ratio, ratio).sum(axis=2),
            dNc_f.reshape(n, Mf // ratio, ratio).sum(axis=2))


def continuous_error(coarse, fine, N, ratio, tau_f, nu1):
    """Continuous error Dc of the coarse tuple against the fine reference over the coarse intervals.

    The affine fine reference has no orthogonal martingale, so a candidate's M enters Dc as the terminal martingale
    energy E|M_N|^2. A coarse tuple without an M entry contributes zero to that term; its X, Y, Z and U enter as usual.
    The exact coarse benchmark carries no M entry, so its Dc is the sum of the other terms.
    """
    Xc, Yc, Zc, Uc = coarse["X"], coarse["Y"], coarse["Z"], coarse["U"]
    Xf, Yf, Zf, Uf = fine["X"], fine["Y"], fine["Z"], fine["U"]
    xysup = 0.0
    zint = uint = 0.0
    for i in range(N):
        a, b = i * ratio, (i + 1) * ratio
        xysup = max(xysup, np.max([np.mean((Xc[:, i] - Xf[:, j]) ** 2)
                                   + np.mean((Yc[:, i] - Yf[:, j]) ** 2)
                                   for j in range(a, b + 1)]))
        for j in range(a, b):
            zint += np.mean((Zc[:, i] - Zf[:, j]) ** 2) * tau_f
            uint += np.mean((Uc[:, i] - Uf[:, j]) ** 2) * nu1 * tau_f
    x_terminal = float(np.mean((Xc[:, N] - Xf[:, -1]) ** 2))
    y_terminal = float(np.mean((Yc[:, N] - Yf[:, -1]) ** 2))
    m_terminal = float(np.mean(coarse["M"][:, N] ** 2)) if "M" in coarse else 0.0
    return float(xysup + x_terminal + y_terminal + zint + uint + m_terminal)


def path_remainder(fine, N, ratio):
    """The fine solution's path-regularity modulus R over the N coarse intervals; it depends on the reference only.

    On the base scalar reference the integrands Z and U are the constant 1/4, so their projection terms vanish and R
    is the X/Y fine-node maximum; a reference with nonconstant Z or U raises.
    """
    Xf, Yf, Zf, Uf = fine["X"], fine["Y"], fine["Z"], fine["U"]
    if np.ptp(Zf) != 0.0 or np.ptp(Uf) != 0.0:
        raise ValueError("path_remainder needs a fine reference with constant Z and U")
    rxy = 0.0
    for i in range(N):
        a, b = i * ratio, (i + 1) * ratio
        rxy = max(rxy, np.max([np.mean((Xf[:, j] - Xf[:, a]) ** 2)
                               + np.mean((Yf[:, j] - Yf[:, a]) ** 2)
                               for j in range(a, b + 1)]))
    return float(rxy)
