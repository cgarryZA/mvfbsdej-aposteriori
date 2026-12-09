"""Scalar MV-FBSDEJ benchmark whose drift couples to the first moments of the whole tuple (X, Y, Z, U)."""
import math

import numpy as np

from fbsdej_certify.estimator import certify_full as _certify_full, dpi as _dpi
from mvfbsdej.linear import model

DEFAULT = dict(T=1.0, beta1=1.0, beta2=1.0, nu1=1.0, x0_std=1.0, sig0=0.5, h0=0.5,
            lamX=0.15, lamY=0.10, lamZ=0.08, lamU=0.06, x0_mean=0.0)
# The terminal condition is g(x) = x (A_N = 1 in solve_deterministic), so G = 1 and c_G = s_min(G)^-2 = 1.
C_G = 1.0


def eq_resid(p, N, tau, A, m, C, Z, U):
    """Sup-norm residual of the mean and offset recurrences at (m, C), including C_N = 0."""
    b1 = p["beta1"]
    EY = A[:N] * m[:N] + C[:N]
    frak = (p["lamX"] * m[:N] + p["lamY"] * EY + p["lamZ"] * Z
            + p["lamU"] * p["nu1"] * U)
    r_m = np.max(np.abs(m[1:] - m[:N] - tau * (frak - b1 * EY)))
    r_C = np.max(np.abs((1.0 + b1 * tau * A[1:]) * C[:N] - C[1:] - tau * A[1:] * frak))
    return float(max(r_m, r_C, abs(C[N])))


PICARD_MAX_ITERS = 200
# Tolerance on eq_resid relative to the size of the solution, max(1, max|m|, max|C|): at the base parameters, where
# m and C are below 1, it is the absolute 1e-15; a larger solution is not refused for round-off in its last digits.
PICARD_EQ_TOL = 1e-15


def solve_deterministic(p, N, tau):
    """A_i (Riccati), m_i (forward mean) and C_i (backward constant) of the exact discrete full-law solution.

    Each Picard sweep updates C backward from the current m, then m forward; iteration stops
    once the recurrence residual eq_resid falls below PICARD_EQ_TOL times max(1, max|m|, max|C|), within
    PICARD_MAX_ITERS sweeps.
    """
    b1, b2 = p["beta1"], p["beta2"]
    lamX, lamY, lamZ, lamU = p["lamX"], p["lamY"], p["lamZ"], p["lamU"]
    sig0, h0, nu1 = p["sig0"], p["h0"], p["nu1"]
    A = np.zeros(N + 1)
    A[N] = 1.0
    for i in range(N - 1, -1, -1):
        A[i] = (A[i + 1] + b2 * tau) / (1.0 + b1 * tau * A[i + 1])
    K = 1.0 + b1 * A[1:]
    sig = sig0 / K
    hh = h0 / K
    Z = A[1:] * sig
    U = A[1:] * hh
    m = np.zeros(N + 1)
    C = np.zeros(N + 1)
    m[0] = p["x0_mean"]
    for n_iter in range(1, PICARD_MAX_ITERS + 1):
        m_prev, C_prev = m.copy(), C.copy()
        C[N] = 0.0
        for i in range(N - 1, -1, -1):
            D_no_C = (lamX * m[i] + lamY * A[i] * m[i] + lamZ * Z[i] + lamU * nu1 * U[i])
            denom = 1.0 + b1 * tau * A[i + 1] - lamY * tau * A[i + 1]
            C[i] = (A[i + 1] * D_no_C * tau + C[i + 1]) / denom
        for i in range(N):
            EY = A[i] * m[i] + C[i]
            D_i = lamX * m[i] + lamY * EY + lamZ * Z[i] + lamU * nu1 * U[i]
            m[i + 1] = m[i] + (D_i - b1 * EY) * tau
        change = float(max(np.max(np.abs(m - m_prev)), np.max(np.abs(C - C_prev))))
        resid = eq_resid(p, N, tau, A, m, C, Z, U)
        tol = PICARD_EQ_TOL * max(1.0, float(np.max(np.abs(m))), float(np.max(np.abs(C))))
        if resid < tol:
            break
    if not (resid < tol):
        raise RuntimeError(
            f"solve_deterministic: Picard did not converge after {n_iter} iterations (residual={resid:.3e}, "
            f"tolerance={tol:g}, N={N}, tau={tau:g}).")
    picard_diag = dict(eq_resid=resid, iter_change=change, iters=n_iter, eq_tol=tol, max_iters=PICARD_MAX_ITERS)
    return A, m, C, sig, hh, Z, U, picard_diag


def simulate_exact(p, N, tau, n_paths, rng):
    if tau <= 0.0:
        raise ValueError(f"fulllaw.simulate_exact: tau must be > 0 (got {tau})")
    if N < 1:
        raise ValueError(f"fulllaw.simulate_exact: N must be >= 1 (got {N})")
    if p["nu1"] < 0.0:
        raise ValueError(f"fulllaw.simulate_exact: intensity nu1 must be >= 0 (got {p['nu1']})")
    b1 = p["beta1"]
    A, m, C, sig, hh, Z, U, picard_diag = solve_deterministic(p, N, tau)
    dW = rng.normal(0.0, np.sqrt(tau), size=(n_paths, N))
    dNc = (rng.poisson(p["nu1"] * tau, size=(n_paths, N)).astype(float)
           - p["nu1"] * tau)
    X = np.zeros((n_paths, N + 1))
    X[:, 0] = m[0] + p["x0_std"] * rng.normal(size=n_paths)
    lamX, lamY, lamZ, lamU, nu1 = (p["lamX"], p["lamY"], p["lamZ"],
                                   p["lamU"], p["nu1"])
    for i in range(N):
        EY = A[i] * m[i] + C[i]
        D_i = lamX * m[i] + lamY * EY + lamZ * Z[i] + lamU * nu1 * U[i]
        Yi = A[i] * X[:, i] + C[i]
        bi = D_i - b1 * Yi
        X[:, i + 1] = X[:, i] + bi * tau + sig[i] * dW[:, i] + hh[i] * dNc[:, i]
    Y = A[None, :] * X + C[None, :]
    # Deterministic integrands: read-only pathwise views of Z and U.
    Zp = np.broadcast_to(Z[None], (n_paths, N))
    Up = np.broadcast_to(U[None], (n_paths, N))
    return dict(A=A, m=m, C=C, Z=Z, U=U, X=X, Y=Y, Zp=Zp, Up=Up,
                dW=dW, dNc=dNc, tau=tau, picard=picard_diag)


def perturb(ex, mode, eps):
    """The scalar benchmark's perturbation field (mvfbsdej.linear.model.perturb) applied to the full-law tuple."""
    N = ex["X"].shape[1] - 1
    return model.perturb(dict(X=ex["X"], Y=ex["Y"], Z=ex["Zp"], U=ex["Up"], dW=ex["dW"]), mode, eps, N, ex["tau"])


def estim_and_Dpi(p, ex, ref_means, Xh, Yh, Zh, Uh, Mh, N, tau):
    """(E_pi, D_pi) of a candidate against the reference ex; ref_means = the sample means over paths of ex's X, Y, Zp
    and Up, computed once per reference by the caller."""
    mX, mY, mZ, mU = ref_means
    b1, b2, nu1 = p["beta1"], p["beta2"], p["nu1"]
    lamX, lamY, lamZ, lamU = p["lamX"], p["lamY"], p["lamZ"], p["lamU"]
    A = ex["A"]
    dW, dNc = ex["dW"], ex["dNc"]
    mhat = ex["m"] + (Xh.mean(0) - mX)
    EYhat = (A * ex["m"]) + ex["C"] + (Yh.mean(0) - mY)
    EZhat = ex["Z"] + (Zh.mean(0) - mZ)
    EUhat = ex["U"] + (Uh.mean(0) - mU)
    Dmean = lamX * mhat[:N] + lamY * EYhat[:N] + lamZ * EZhat + lamU * nu1 * EUhat
    bhat = Dmean[None, :] - b1 * Yh[:, :N]
    sighat = p["sig0"] - b1 * Zh
    hhat = p["h0"] - b1 * Uh
    fhat = b2 * Xh[:, :N]
    dX = Xh[:, 1:] - Xh[:, :N]
    rhoX = dX - bhat * tau - sighat * dW - hhat * dNc
    dY = Yh[:, 1:] - Yh[:, :N]
    rhoY = dY + fhat * tau - Zh * dW - Uh * dNc - (Mh[:, 1:] - Mh[:, :N])
    rX0 = Xh[:, 0] - ex["X"][:, 0]
    rYT = Yh[:, N] - Xh[:, N]
    Epi = _certify_full(rhoX, rhoY, rX0, rYT, tau)["Epi"]
    Dpi = _dpi(Xh, Yh, Zh, Uh, Mh, ex["X"], ex["Y"], ex["Zp"], ex["Up"], nu1, tau, N)
    return Epi, Dpi


def interior_matrix(b1, b2, lamX, lamY, lamZ, lamU, c_G, nu1):
    """Symmetric 4x4 dissipation-form matrix for the channel means v = (dXbar, dYbar, dZbar, dUbar).

    The matrix of Remark D.2 with kappa_F = b1, kappa_B = b2 and nu(E) = nu1; the factors
    nu1 come from the L^2(nu) pairing of the U-component. Assumption (A4) holds when the matrix is positive definite,
    with the coefficient :func:`interior_floor` returns (the smallest eigenvalue of this matrix only when nu1 = 1).
    """
    off_xy = -lamX * np.sqrt(c_G) / 2.0
    off_zy = -lamZ / 2.0
    off_uy = -lamU * nu1 / 2.0
    return np.array([
        [b2,      off_xy,        0.0,    0.0],
        [off_xy,  b1 - lamY,     off_zy, off_uy],
        [0.0,     off_zy,        b1,     0.0],
        [0.0,     off_uy,        0.0,    b1 * nu1],
    ])


def interior_floor(b1, b2, lamX, lamY, lamZ, lamU, c_G, nu1):
    """The common (A4) coefficient bound: the minimum of v'Mv / v'Wv over v != 0 with W = diag(1, 1, 1, nu1), the
    smallest eigenvalue of D M D with D = diag(1, 1, 1, nu1 ** -0.5) for nu1 > 0 (:func:`interior_matrix` is M). It
    equals the smallest eigenvalue of M itself when nu1 = 1. For nu1 = 0 the U coordinate has zero weight and its row
    and column of M vanish, so the minimum is taken over the remaining three coordinates. A negative nu1 raises."""
    mat = interior_matrix(b1, b2, lamX, lamY, lamZ, lamU, c_G, nu1)
    if nu1 == 0:
        return float(np.linalg.eigvalsh(mat[:3, :3]).min())
    d = np.array([1.0, 1.0, 1.0, 1.0 / math.sqrt(nu1)])
    return float(np.linalg.eigvalsh(d[:, None] * mat * d[None, :]).min())
