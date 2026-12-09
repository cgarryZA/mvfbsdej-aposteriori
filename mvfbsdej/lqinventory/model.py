"""Finite-activity mean-field LQ inventory-control benchmark with an exact solution (X, Y, Z, U) of the discrete
equations as reference: dynamics, training loss, frozen means of X and Y, estimator channels and error components."""
import numpy as np

from mvfbsdej.methods import split_sample
from mvfbsdej.util import check_unit_horizon, error_components

DEFAULT = dict(T=1.0, kappa=0.5, eta=0.3, R=1.0, Q=1.0, Qbar=0.8,
            QT=0.9, QbarT=0.7, sigma=0.4, delta=0.3, nu=1.0,
            m0=0.5, x0_std=0.2)


def disc_riccati(p, N, tau):
    """Exact discrete Riccati coefficients P_i and Pi_i, and the deterministic mean m_i."""
    kap, eta, R = p["kappa"], p["eta"], p["R"]
    Q, Qb = p["Q"], p["Qbar"]
    P = np.zeros(N + 1)
    Pi = np.zeros(N + 1)
    P[N], Pi[N] = p["QT"], p["QbarT"]
    for i in range(N, 0, -1):
        dP = 1.0 + tau * kap + tau * P[i] / R
        dPi = 1.0 + tau * (kap + eta) + tau * Pi[i] / R
        P[i - 1] = (P[i] * (1.0 - tau * kap) + tau * Q) / dP
        Pi[i - 1] = (Pi[i] * (1.0 - tau * (kap + eta)) + tau * Qb) / dPi
    m = np.zeros(N + 1)
    m[0] = p["m0"]
    for i in range(N):
        m[i + 1] = m[i] * (1.0 - tau * (kap + eta + Pi[i] / R))
    return P, Pi, m


def simulate_noise(p, N, tau, n_paths, rng):
    """Draw Brownian increments, compensated Poisson increments and initial states, in that order."""
    if tau <= 0.0:
        raise ValueError(f"simulate_noise: tau must be > 0 (got {tau})")
    if N < 1:
        raise ValueError(f"simulate_noise: N must be >= 1 (got {N})")
    if p["nu"] < 0.0:
        raise ValueError(f"simulate_noise: jump intensity nu must be >= 0 (got {p['nu']})")
    dW = rng.normal(0.0, np.sqrt(tau), size=(n_paths, N))
    dNc = rng.poisson(p["nu"] * tau, size=(n_paths, N)).astype(float) - p["nu"] * tau
    x0 = p["m0"] + p["x0_std"] * rng.normal(size=n_paths)
    return dict(dW=dW, dNc=dNc, x0=x0)


def forward_step(p, X, Y, mean, tau, dW, dNc):
    """One Euler step X + b tau + sigma dW + delta dNc of the inventory, with b = -kappa X - eta m - Y/R for the law
    mean m supplied by the caller (NumPy or torch)."""
    b = -p["kappa"] * X - p["eta"] * mean - (1.0 / p["R"]) * Y
    return X + b * tau + p["sigma"] * dW + p["delta"] * dNc


def pilot_mean_paths(p, x0, increments, tau, controls, terminal_y, mean, feed=None):
    """The mean paths mX_0, ..., mX_N of X and mY_0, ..., mY_N of Y along the Euler recursion of forward_step, as
    float64 arrays.

    x0 is the initial state; increments yields the pair (dW_i, dNc_i) of each of the N steps; controls(i, X) returns
    (Y, Z, U) at step i and terminal_y(X_N) returns Y_N; mean(V) is the particle mean of V, whose float64 value is
    stored; feed(m, X), when given, converts the stored mean of X to the type the dynamics runs in (the identity by
    default)."""
    X = x0
    m = mean(X)
    mX, mY = [float(m)], []
    for i, (dW_i, dNc_i) in enumerate(increments):
        Yi = controls(i, X)[0]
        mY.append(float(mean(Yi)))
        X = forward_step(p, X, Yi, m if feed is None else feed(m, X), tau, dW_i, dNc_i)
        m = mean(X)
        mX.append(float(m))
    mY.append(float(mean(terminal_y(X))))
    return np.array(mX), np.array(mY)


def candidate_paths(p, x0, mX, increments, tau, controls, terminal_y):
    """split_sample.candidate_paths with forward_step as the Euler step, driven by the control Y alone, and the law mean
    frozen at mX[i] at step i."""
    return split_sample.candidate_paths(
        x0, increments, controls, terminal_y,
        lambda i, X, Y, Z, U, dW_i, dNc_i: forward_step(p, X, Y, mX[i], tau, dW_i, dNc_i))


def training_loss(net, p, N, tau, x0, dW, dNc):
    """Euler-simulate inventory X forward with the net's control -(1/R)Y and the particle mean; return the mesh-scaled
    FBSNN consistency loss, with interior terms weighted 1/tau. net is the network, a torch.nn.Module called as
    net(t, x) that returns (Y, Z, U); x0, dW and dNc are Torch tensors. Torch is not needed to import this module."""
    check_unit_horizon(p, N, tau)
    kap, eta = p["kappa"], p["eta"]
    Q, Qb = p["Q"], p["Qbar"]
    QT, QbT = p["QT"], p["QbarT"]
    X = x0
    Ys, Zs, Us, Xs = [], [], [], [x0]
    for i in range(N):
        Yi, Zi, Ui = net(i / N, X)
        Ys.append(Yi)
        Zs.append(Zi)
        Us.append(Ui)
        X = forward_step(p, X, Yi, X.mean(), tau, dW[:, i:i + 1], dNc[:, i:i + 1])
        Xs.append(X)
    YN, _, _ = net(1.0, X)
    Ys.append(YN)
    mN = X.mean()
    gN = QT * (X - mN) + QbT * mN
    loss = ((YN - gN) ** 2).mean()
    w = 1.0 / tau
    for i in range(N):
        mi = Xs[i].mean()
        myi = Ys[i].mean()
        fi = -kap * Ys[i] - eta * myi + Q * (Xs[i] - mi) + Qb * mi
        Yprop = Ys[i] - fi * tau + Zs[i] * dW[:, i:i + 1] + Us[i] * dNc[:, i:i + 1]
        loss = loss + w * ((Ys[i + 1] - Yprop) ** 2).mean()
    return loss


def build_reference(p, N, tau, dW, dNc, x0):
    """Exact discrete tuple (X, Y, Z, U) on the given driving noise dW, dNc (n_paths, N) and initial condition x0."""
    sig, dlt = p["sigma"], p["delta"]
    P, Pi, m = disc_riccati(p, N, tau)
    n_paths = dW.shape[0]
    X = np.zeros((n_paths, N + 1))
    X[:, 0] = x0
    for i in range(N):
        xi = X[:, i] - m[i]
        Yi = P[i] * xi + Pi[i] * m[i]
        X[:, i + 1] = forward_step(p, X[:, i], Yi, m[i], tau, dW[:, i], dNc[:, i])
    xi = X - m[None, :]
    Y = P[None, :] * xi + Pi[None, :] * m[None, :]
    # Deterministic integrands: read-only (n_paths, N) views of one vector each.
    Z = np.broadcast_to(P[1:] * sig, (n_paths, N))
    U = np.broadcast_to(P[1:] * dlt, (n_paths, N))
    return dict(P=P, Pi=Pi, m=m, X=X, Y=Y, Z=Z, U=U, dW=dW, dNc=dNc)


def residuals(p, Xh, Yh, Zh, Uh, Mh, N, tau, *, dW, dNc, xi0, mhat, yhat):
    """Forward, backward, initial and terminal residuals of a candidate tuple.

    Args:
        dW, dNc: driving increments, shape (n, N).
        xi0: initial condition, shape (n,).
        mhat: scored E[X] path, shape (N+1,).
        yhat: scored E[Y] path, shape (N+1,).
    """
    if tau <= 0.0:
        raise ValueError(f"lqinventory.residuals: tau must be > 0 (got {tau})")
    if N < 1:
        raise ValueError(f"lqinventory.residuals: N must be >= 1 (got {N})")
    kap, eta, R = p["kappa"], p["eta"], p["R"]
    Q, Qb, sig, dlt = p["Q"], p["Qbar"], p["sigma"], p["delta"]
    QT, QbT = p["QT"], p["QbarT"]
    mhat = np.asarray(mhat, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    xih = Xh[:, :N] - mhat[None, :N]
    bhat = -kap * Xh[:, :N] - eta * mhat[None, :N] - (1.0 / R) * Yh[:, :N]
    rhoX = (Xh[:, 1:] - Xh[:, :N]) - bhat * tau - sig * dW - dlt * dNc
    fhat = -kap * Yh[:, :N] - eta * yhat[None, :N] + Q * xih + Qb * mhat[None, :N]
    rhoY = ((Yh[:, 1:] - Yh[:, :N]) + fhat * tau - Zh * dW - Uh * dNc
            - (Mh[:, 1:] - Mh[:, :N]))
    rX0 = Xh[:, 0] - np.asarray(xi0, dtype=float)
    rYT = Yh[:, N] - (QT * (Xh[:, N] - mhat[N]) + QbT * mhat[N])
    CX = np.cumsum(rhoX, axis=1)
    CY = np.cumsum(rhoY, axis=1)
    return rhoX, rhoY, rX0, rYT, CX, CY


def true_error(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau, *, components=False):
    """Full discrete tuple error D_pi = dX + dY + dZ + dU + dM against the exact reference; with components, the
    five terms D_X, D_Y, D_Z, D_U, D_M instead."""
    parts = error_components(Xh, Yh, Zh, Uh, Mh[:, N], ex, p["nu"], tau)
    return parts if components else total_error(parts)


def total_error(parts):
    """D_pi as the left-to-right sum D_X + D_Y + D_Z + D_U + D_M of the components returned by Dpi."""
    return parts["D_X"] + parts["D_Y"] + parts["D_Z"] + parts["D_U"] + parts["D_M"]


def score_E(cand, frozen, md):
    """The estimator channels of a candidate rolled out on the samples md, with the means of X and Y frozen at
    frozen.stats["mX"] and frozen.stats["mY"] and the martingale of the candidate zero."""
    N, tau = md.N, md.tau
    Mh = np.broadcast_to(0.0, (cand.Xh.shape[0], N + 1))
    _, _, rX0, rYT, CX, CY = residuals(md.params, cand.Xh, cand.Yh, cand.Zh, cand.Uh, Mh, N, tau,
                                       dW=md.dW, dNc=md.dNc, xi0=md.x0,
                                       mhat=frozen.stats["mX"], yhat=frozen.stats["mY"])
    return split_sample.channels(rX0, rYT, CX, CY)


def true_D(cand, exact, md):
    """D_pi of a candidate rolled out on the samples md against the exact tuple built on the same driving inputs."""
    Mh = np.broadcast_to(0.0, (cand.Xh.shape[0], md.N + 1))
    return float(true_error(md.params, exact, cand.Xh, cand.Yh, cand.Zh, cand.Uh, Mh, md.N, md.tau))


def true_D_parts(cand, exact, md):
    """(D_pi, its five components D_X, D_Y, D_Z, D_U, D_M); D_pi is the value true_D returns."""
    Mh = np.broadcast_to(0.0, (cand.Xh.shape[0], md.N + 1))
    parts = true_error(md.params, exact, cand.Xh, cand.Yh, cand.Zh, cand.Uh, Mh, md.N, md.tau, components=True)
    return total_error(parts), parts


def control_cost(p, X, u, tau):
    """Per-path realised cost J = int_0^T (Q(X-m)^2 + Qbar m^2 + R u^2) dt + QT(X_T-m_T)^2 + Qbar_T m_T^2, with m the empirical mean of the cohort."""
    N = u.shape[1]
    m = X.mean(axis=0)
    run = (p["Q"] * (X[:, :N] - m[None, :N]) ** 2
           + p["Qbar"] * m[None, :N] ** 2
           + p["R"] * u ** 2).sum(axis=1) * tau
    term = p["QT"] * (X[:, N] - m[N]) ** 2 + p["QbarT"] * m[N] ** 2
    return run + term
