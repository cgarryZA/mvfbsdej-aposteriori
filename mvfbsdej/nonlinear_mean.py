"""Monotone scalar jump benchmark whose driver adds the term law_strength * tanh(E[X] / law_scale)."""
import numpy as np

from fbsdej_certify.estimator import linear_model
import mvfbsdej.linear.model


def params(strength):
    """The coefficients at law strength: those of the linear benchmark with initial mean 3/4 and law scale 1/2."""
    return dict(mvfbsdej.linear.model.DEFAULT, x0_mean=0.75, law_strength=float(strength), law_scale=0.5)


def model(p):
    base = linear_model(p)
    strength, scale = p["law_strength"], p["law_scale"]
    return base._replace(
        name="nonlinear_mean",
        f=lambda X, Y, Z, U, m, N: base.f(X, Y, Z, U, m, N)
        + strength * np.tanh(m[None, :N] / scale))


PICARD_MAX_ITERS = 500
# The largest change of the mean path in the last sweep that solve_deterministic accepts, as in the linear benchmark.
PICARD_TOL = mvfbsdej.linear.model.PICARD_TOL


def solve_deterministic(p, N, tau):
    """Solve the coupled mean/offset recurrences by fixed-point iteration; RuntimeError when the mean path still
    moves by PICARD_TOL or more after PICARD_MAX_ITERS sweeps."""
    A, m, C, _ = mvfbsdej.linear.model.solve_deterministic(p, N, tau)
    strength, scale = p["law_strength"], p["law_scale"]
    if strength == 0:
        return A, m, C
    for _ in range(PICARD_MAX_ITERS):
        C[N] = p["G_bar"] * m[N]
        for i in range(N - 1, -1, -1):
            C[i] = ((p["a_bar"] * A[i + 1] + p["c_bar"]) * m[i] * tau
                    + strength * tau * np.tanh(m[i] / scale) + C[i + 1]) \
                / (1 + p["beta1"] * A[i + 1] * tau)
        previous = m.copy()
        for i in range(N):
            m[i + 1] = m[i] + tau * (p["a_bar"] * m[i]
                                      - p["beta1"] * (A[i] * m[i] + C[i]))
        if np.max(np.abs(m - previous)) < PICARD_TOL:
            return A, m, C
    raise RuntimeError("Nonlinear mean/offset reference did not converge")


def shift_reference(p, ex, N, tau):
    """Shift the affine reference's deterministic mean; centred dynamics are unchanged."""
    A, m, C = solve_deterministic(p, N, tau)
    X = ex["X"] + (m - ex["m"])[None, :]
    return dict(ex, A=A, m=m, C=C, X=X, Y=A[None, :] * X + C[None, :])


def build_reference(p, N, tau, dW, dNc, x0):
    """The exact tuple on the driving inputs (dW, dNc, x0): the linear benchmark's, with its deterministic mean shifted to
    the nonlinear one."""
    return shift_reference(p, mvfbsdej.linear.model.build_discrete(p, N, tau, dW, dNc, x0), N, tau)


def training_loss(net, p, N, tau, x0, dW, dNc):
    """The linear benchmark's mesh-scaled FBSNN loss with the driver's added law term strength * tanh(m / scale)."""
    import torch

    return mvfbsdej.linear.model.training_loss(net, p, N, tau, x0, dW, dNc,
                                       law_term=lambda m: p["law_strength"] * torch.tanh(m / p["law_scale"]))
