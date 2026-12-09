"""Sine-terminal benchmark: exact discrete tuple with an endogenous nonzero orthogonal martingale M^pi."""
import numpy as np

from fbsdej_certify.estimator import (
    Model, certify_full, dpi as _dpi, residuals as _engine_residuals)
from mvfbsdej.linear.model import perturb as _linear_perturb

DEFAULT = dict(T=1.0, a=1.0, eps=0.3, k=2.0, beta2=0.5,
                 sig0=0.4, h0=0.3, nu1=1.0,
                 x0_mean=0.3, x0_std=0.5)


def alpha_terminal(p):
    """The terminal coercivity margin alpha = a - |eps*k|, returned whether or not it is positive; simulate_exact
    requires alpha > 0."""
    return p["a"] - abs(p["eps"] * p["k"])


def one_step_cf(p, tau):
    """The one-step characteristic factor phi = E[exp(ik(sig0 dW + h0 dNc))] of the compensated increments over a step
    of size tau, and the per-jump phase w = exp(i k h0), in that order."""
    k, sig0, h0, nu1 = p["k"], p["sig0"], p["h0"], p["nu1"]
    phi_g = np.exp(-0.5 * (k * sig0) ** 2 * tau)
    w = np.exp(1j * k * h0)
    phi_j = np.exp(nu1 * tau * (w - 1.0) - 1j * k * nu1 * h0 * tau)
    return phi_g * phi_j, w


def simulate_exact(p, N, tau, n_paths, rng):
    """Exact discrete tuple (X, Y, Z, U, M) on freshly drawn increments."""
    if tau <= 0.0:
        raise ValueError(f"sine.simulate_exact: tau must be > 0 (got {tau})")
    if N < 1:
        raise ValueError(f"sine.simulate_exact: N must be >= 1 (got {N})")
    if abs(N * tau - p["T"]) > 1e-12 * max(1.0, abs(p["T"])):
        raise ValueError(f"sine.simulate_exact: N*tau={N * tau:g} differs from T={p['T']:g}.")
    if p["nu1"] < 0.0:
        raise ValueError(f"sine.simulate_exact: intensity nu1 must be >= 0 (got {p['nu1']})")
    alpha = alpha_terminal(p)
    if not alpha > 0.0:
        raise ValueError(
            f"sine.simulate_exact: terminal monotonicity margin a - abs(eps*k) = {alpha:g} "
            f"must be > 0 (a={p['a']}, eps={p['eps']}, k={p['k']}).")
    a, eps, k, beta2 = p["a"], p["eps"], p["k"], p["beta2"]
    sig0, h0, nu1, T = p["sig0"], p["h0"], p["nu1"], p["T"]
    dW = rng.normal(0.0, np.sqrt(tau), size=(n_paths, N))
    dNc = rng.poisson(nu1 * tau, size=(n_paths, N)).astype(float) - nu1 * tau
    X = np.empty((n_paths, N + 1))
    X[:, 0] = p["x0_mean"] + p["x0_std"] * rng.normal(size=n_paths)
    for i in range(N):
        X[:, i + 1] = X[:, i] + sig0 * dW[:, i] + h0 * dNc[:, i]

    phi, w = one_step_cf(p, tau)
    t = tau * np.arange(N + 1)
    A = a + beta2 * (T - t)
    Psi = phi ** (N - np.arange(N + 1))

    E = np.exp(1j * k * X)
    Y = A[None, :] * X + eps * np.imag(Psi[None, :] * E)
    Z = sig0 * (A[1:][None, :] + eps * k * np.real(Psi[:N][None, :] * E[:, :N]))
    U = h0 * A[1:][None, :] + eps * np.imag((w - 1.0) * Psi[:N][None, :] * E[:, :N])

    M = np.zeros((n_paths, N + 1))
    dY = Y[:, 1:] - Y[:, :N]
    dM = dY + beta2 * X[:, :N] * tau - Z * dW - U * dNc
    M[:, 1:] = np.cumsum(dM, axis=1)
    return dict(X=X, Y=Y, Z=Z, U=U, M=M, dW=dW, dNc=dNc, A=A)


def _sine_model(p):
    a, eps, k, beta2, sig0, h0 = (p["a"], p["eps"], p["k"], p["beta2"],
                                  p["sig0"], p["h0"])
    return Model(
        name="sine",
        b=lambda X, Y, Z, U, mhat, N: np.zeros_like(X[:, :N]),
        sigma=lambda X, Y, Z, U, mhat, N: np.full_like(X[:, :N], sig0),
        h=lambda X, Y, Z, U, mhat, N: np.full_like(X[:, :N], h0),
        f=lambda X, Y, Z, U, mhat, N: beta2 * X[:, :N],
        g=lambda XN, mN: a * XN + eps * np.sin(k * XN),
    )


def perturb(ex, mode, eps_p, N, tau):
    """Candidate = exact tuple + eps_p*(adapted field), keeping the exact M^pi baseline.

    Args:
        mode: X, Y, Z, U, M or all.
    """
    Xh, Yh, Zh, Uh, Mh = _linear_perturb(ex, mode, eps_p, N, tau)
    return Xh, Yh, Zh, Uh, Mh + ex["M"]


def estimators(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau):
    """E_pi and local R_pi for a candidate via the shared engine."""
    mhat = np.zeros(N + 1)
    rhoX, rhoY, rX0, rYT, CX, CY = _engine_residuals(
        _sine_model(p), Xh, Yh, Zh, Uh, Mh,
        ex["dW"], ex["dNc"], tau, N, ex["X"][:, 0], mhat)
    out = certify_full(rhoX, rhoY, rX0, rYT, tau, CX=CX, CY=CY)
    return out["Epi"], out["Rpi"]


def true_error(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau):
    """D_pi against the exact tuple, including the endogenous M^pi baseline."""
    return _dpi(Xh, Yh, Zh, Uh, Mh, ex["X"], ex["Y"], ex["Z"], ex["U"],
                p["nu1"], tau, N, refM=ex["M"])
