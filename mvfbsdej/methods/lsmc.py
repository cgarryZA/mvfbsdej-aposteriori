"""Picard/LSMC regression for the scalar linear benchmark: fitted fields, the interacting forward pass, the
backward least-squares sweep shared by the development sweep and the production cohort, and the evaluation of fitted
fields as a candidate on supplied NumPy driving samples."""
import numpy as np

from mvfbsdej.linear import model
from mvfbsdej.methods import split_sample


class Fields:
    """Per-node raw-polynomial fields y_i(x) = a0 + a1 x + a2 x^2; the linear basis stores a2 = 0."""

    def __init__(self, aY, aZ, aU):
        self.aY, self.aZ, self.aU = aY, aZ, aU

    @staticmethod
    def zero(N):
        return Fields(np.zeros((N + 1, 3)), np.zeros((N, 3)), np.zeros((N, 3)))

    @staticmethod
    def _ev(a, i, x):
        return a[i, 0] + a[i, 1] * x + a[i, 2] * x * x

    def y(self, i, x):
        return self._ev(self.aY, i, x)

    def z(self, i, x):
        return self._ev(self.aZ, i, x)

    def u(self, i, x):
        return self._ev(self.aU, i, x)

    def mix(self, other, theta):
        return Fields((1 - theta) * self.aY + theta * other.aY,
                      (1 - theta) * self.aZ + theta * other.aZ,
                      (1 - theta) * self.aU + theta * other.aU)

    def max_abs(self):
        return float(max(np.abs(self.aY).max(), np.abs(self.aZ).max(),
                         np.abs(self.aU).max()))

    def state_dict(self):
        return {k: getattr(self, k) for k in ("aY", "aZ", "aU")}


def forward(fields, p, tau, x0, dW, dNc, lam=1.0):
    """Interacting forward pass of every path under fields, with the feedback scaled by the continuation parameter
    lam; returns the states X (paths, N + 1) and their empirical means m (N + 1)."""
    N = dW.shape[1]
    X = np.empty((x0.shape[0], N + 1))
    X[:, 0] = x0
    m = np.empty(N + 1)
    for i in range(N):
        m[i] = X[:, i].mean()
        b = p["a_bar"] * m[i] - lam * p["beta1"] * fields.y(i, X[:, i])
        sig = p["sig0"] - lam * p["beta1"] * fields.z(i, X[:, i])
        h = p["h0"] - lam * p["beta1"] * fields.u(i, X[:, i])
        X[:, i + 1] = X[:, i] + b * tau + sig * dW[:, i] + h * dNc[:, i]
    m[N] = X[:, N].mean()
    return X, m


BASES = ("LIN", "QC")


def _check_basis(basis):
    if basis not in BASES:
        raise ValueError(f"unknown LSMC basis {basis!r}; choose from {BASES}")


def design(x, mu, sd, basis):
    """The standardised design matrix of basis "LIN" (1, s) or "QC" (1, s, s^2 - 1) at s = (x - mu) / sd."""
    _check_basis(basis)
    s = (x - mu) / sd
    if basis == "LIN":
        return np.stack([np.ones_like(s), s], axis=1)
    return np.stack([np.ones_like(s), s, s * s - 1.0], axis=1)


def to_raw(coef, mu, sd, basis):
    """Standardised-basis coefficients to raw (a0, a1, a2)."""
    _check_basis(basis)
    if basis == "LIN":
        c0, c1 = coef
        return np.array([c0 - c1 * mu / sd, c1 / sd, 0.0])
    c0, c1, c2 = coef
    a2 = c2 / sd ** 2
    a1 = c1 / sd - 2.0 * c2 * mu / sd ** 2
    a0 = c0 - c2 - c1 * mu / sd + c2 * mu ** 2 / sd ** 2
    return np.array([a0, a1, a2])


def fit(phi, target, ridge):
    """Least-squares (ridge = 0) or ridge coefficients of target on phi and the singular values of phi; (None, None)
    when an input is not finite or the factorisation fails."""
    if not (np.isfinite(phi).all() and np.isfinite(target).all()):
        return None, None
    if ridge > 0.0:
        try:
            sv = np.linalg.svd(phi, compute_uv=False)
            A = phi.T @ phi + ridge * np.eye(phi.shape[1])
            return np.linalg.solve(A, phi.T @ target), sv
        except np.linalg.LinAlgError:
            return None, None
    try:
        coef, _, _, sv = np.linalg.lstsq(phi, target, rcond=None)
    except np.linalg.LinAlgError:
        return None, None
    return coef, sv


def backward(X, m, p, tau, dW, dNc, basis, ridge, n_fit):
    """Backward regression sweep over the forward states X with means m.

    Every node is standardised on all rows of X; its regression is fitted on rows [0, n_fit) and its residuals are
    measured on the remaining rows. Y, Z and U at a node are three target columns of one fit. The U target divides by
    the jump intensity, so p["nu1"] must be positive.

    Returns:
        the raw fields, the mean over interior nodes and targets of the squared residual on rows [n_fit, paths)
        (None when no row is held out), and the worst interior condition number, inf when a fitted design is
        exactly singular; (None, inf, inf) when a fit fails.
    """
    if not p["nu1"] > 0.0:
        raise ValueError(f"lsmc.backward: the U regression needs a positive jump intensity nu1, got {p['nu1']!r}")
    _check_basis(basis)
    N = dW.shape[1]
    held_out = n_fit < X.shape[0]
    aY = np.zeros((N + 1, 3))
    aZ = np.zeros((N, 3))
    aU = np.zeros((N, 3))
    mse_sum, mse_cnt, cond_max = 0.0, 0, 0.0
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-8)
    phiN = design(X[:, N], mu[N], sd[N], basis)
    gN = p["G"] * X[:, N] + p["G_bar"] * m[N]
    coef, _ = fit(phiN[:n_fit], gN[:n_fit], ridge)
    if coef is None:
        return None, float("inf"), float("inf")
    aY[N] = to_raw(coef, mu[N], sd[N], basis)
    ynext = Fields._ev(aY, N, X[:, N])
    for i in range(N - 1, -1, -1):
        phi = design(X[:, i], mu[i], sd[i], basis)
        fi = p["beta2"] * X[:, i] + p["c_bar"] * m[i]
        tY = ynext + fi * tau
        tZ = ynext * dW[:, i] / tau
        tU = ynext * dNc[:, i] / (tau * p["nu1"])
        targets = np.stack([tY, tZ, tU], axis=1)
        coef, sv = fit(phi[:n_fit], targets[:n_fit], ridge)
        if coef is None:
            return None, float("inf"), float("inf")
        if held_out:
            resid = targets[n_fit:] - phi[n_fit:] @ coef
        for k, a in enumerate((aY, aZ, aU)):
            a[i] = to_raw(coef[:, k], mu[i], sd[i], basis)
            if held_out:
                mse_sum += float(np.mean(resid[:, k] ** 2))
                mse_cnt += 1
        cond_max = max(cond_max, float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"))
        ynext = Fields._ev(aY, i, X[:, i])
    return Fields(aY, aZ, aU), (mse_sum / mse_cnt if held_out else None), cond_max


def _increments(md):
    """The pairs (dW_i, dNc_i) of columns of the driving noise of md."""
    return ((md.dW[:, i], md.dNc[:, i]) for i in range(md.N))


def _controls(fields):
    return lambda i, X: (fields.y(i, X), fields.z(i, X), fields.u(i, X))


def pilot_stats(fields, md):
    """The particle mean path of X along the samples md under fields, frozen as {"mX": array of length N + 1}."""
    X = np.asarray(md.x0, dtype=np.float64).ravel()
    mX = model.pilot_mean_path(md.params, X, _increments(md), md.tau, _controls(fields), lambda X: X.mean())
    return split_sample.FrozenStats(stats={"mX": mX})


def rollout(fields, md, frozen):
    """The Candidate that fields define along the samples md, driven by the frozen mean path frozen.stats["mX"], with
    float32 paths."""
    X = np.asarray(md.x0, dtype=np.float64).ravel()
    paths = model.candidate_paths(md.params, X, frozen.stats["mX"], _increments(md), md.tau, _controls(fields),
                                   lambda X: fields.y(md.N, X))
    return split_sample.Candidate(*(np.stack(L, 1).astype(np.float32) for L in paths))


# Fitted fields scored on the scalar linear benchmark: the same estimator channels and D_pi as every candidate of it.
EVALUATION = split_sample.Evaluation(pilot_stats=pilot_stats, rollout=rollout, score_E=model.score_E,
                                     true_D=model.true_D)
