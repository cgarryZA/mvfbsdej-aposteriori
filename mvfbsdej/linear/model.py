"""Linear scalar monotone MV-FBSDEJ benchmark: coefficients, exact Euler tuple, perturbation field and estimator wrappers."""
import numpy as np

from fbsdej_certify import estimator as EST
from fbsdej_certify.estimator import (
    certify as _certify, dpi as _dpi, linear_model as _linear_model)
from mvfbsdej.methods import split_sample
from mvfbsdej.util import check_unit_horizon


DEFAULT = dict(T=1.0, a_bar=0.2, beta1=1.0, beta2=1.0, sig0=0.5,
               h0=0.5, nu1=1.0, c_bar=0.2, G=1.0, G_bar=0.2,
               x0_mean=0.0, x0_std=1.0)


PICARD_MAX_ITERS = 60
# The largest change of the mean path in the last Picard sweep that solve_deterministic accepts.
PICARD_TOL = 1e-13


def solve_deterministic(p, N, tau):
    """A_i (Riccati), m_i and C_i of the exact discrete Euler solution, and the Picard diagnostics of this solve."""
    beta1, beta2, a_bar, c_bar, G, G_bar = (p["beta1"], p["beta2"], p["a_bar"],
                                            p["c_bar"], p["G"], p["G_bar"])
    A = np.zeros(N + 1)
    A[N] = G
    for i in range(N - 1, -1, -1):
        A[i] = (A[i + 1] + beta2 * tau) / (1.0 + beta1 * A[i + 1] * tau)
    m = np.zeros(N + 1)
    C = np.zeros(N + 1)
    m[0] = p["x0_mean"]
    resid = np.inf
    n_iter = 0
    for _ in range(PICARD_MAX_ITERS):
        n_iter += 1
        C[N] = G_bar * m[N]
        for i in range(N - 1, -1, -1):
            C[i] = ((A[i + 1] * a_bar + c_bar) * m[i] * tau + C[i + 1]) \
                / (1.0 + beta1 * A[i + 1] * tau)
        m_prev = m.copy()
        for i in range(N):
            Yi_mean = A[i] * m[i] + C[i]
            m[i + 1] = m[i] + (a_bar * m[i] - beta1 * Yi_mean) * tau
        resid = float(np.max(np.abs(m - m_prev)))
        if resid < PICARD_TOL:
            break
    if not (resid < PICARD_TOL):
        raise RuntimeError(
            f"linear Picard solve did not converge (residual {resid:.2e}); "
            f"reduce the couplings or tau")
    return A, m, C, dict(resid=resid, iters=n_iter, tol=PICARD_TOL)


def simulate_exact(p, N, tau, n_paths, rng):
    """Exact discrete Euler tuple on n_paths simulated paths of the grid N, tau.

    Draws dW, dNc and x0 from rng with draw_driving and returns build_discrete on them; the fields, shapes and
    read-only views of the returned dict are described there. ValueError unless tau > 0, N >= 1 and nu1 >= 0."""
    if tau <= 0.0:
        raise ValueError(f"simulate_exact: tau must be > 0 (got {tau})")
    if N < 1:
        raise ValueError(f"simulate_exact: N must be >= 1 (got {N})")
    if p["nu1"] < 0.0:
        raise ValueError(f"simulate_exact: jump intensity nu1 must be >= 0 (got {p['nu1']})")
    return build_discrete(p, N, tau, *draw_driving(p, N, tau, n_paths, rng))


def draw_driving(p, N, tau, n_paths, rng):
    """The driving increments dW, dNc and initial condition x0 of the scalar model, drawn from rng in that order."""
    dW = rng.normal(0.0, np.sqrt(tau), size=(n_paths, N))
    dNc = rng.poisson(p["nu1"] * tau, size=(n_paths, N)).astype(float) - p["nu1"] * tau
    x0 = p["x0_mean"] + p["x0_std"] * rng.normal(size=n_paths)
    return dW, dNc, x0


def forward_step(p, X, Y, Z, U, mean, tau, dW, dNc):
    """One Euler step X + b tau + sigma dW + h dNc of the controlled forward equation, with b = a_bar m - beta1 Y,
    sigma = sig0 - beta1 Z and h = h0 - beta1 U for the law mean m supplied by the caller (NumPy or torch)."""
    b = p["a_bar"] * mean - p["beta1"] * Y
    sig = p["sig0"] - p["beta1"] * Z
    h = p["h0"] - p["beta1"] * U
    return X + b * tau + sig * dW + h * dNc


def pilot_mean_path(p, x0, increments, tau, controls, mean, feed=None):
    """The mean path m_0, ..., m_N of X along the Euler recursion of forward_step, as a float64 array.

    x0 is the initial state; increments yields the pair (dW_i, dNc_i) of each of the N steps; controls(i, X) returns
    (Y, Z, U) at step i; mean(X) is the particle mean of the states, whose float64 value is stored; feed(m, X), when
    given, converts the stored mean to the type the dynamics runs in (the identity by default)."""
    X = x0
    m = mean(X)
    path = [float(m)]
    for i, (dW_i, dNc_i) in enumerate(increments):
        Yi, Zi, Ui = controls(i, X)
        X = forward_step(p, X, Yi, Zi, Ui, m if feed is None else feed(m, X), tau, dW_i, dNc_i)
        m = mean(X)
        path.append(float(m))
    return np.array(path)


def candidate_paths(p, x0, mX, increments, tau, controls, terminal_y):
    """split_sample.candidate_paths with forward_step as the Euler step and the law mean frozen at mX[i] at step i."""
    return split_sample.candidate_paths(
        x0, increments, controls, terminal_y,
        lambda i, X, Y, Z, U, dW_i, dNc_i: forward_step(p, X, Y, Z, U, mX[i], tau, dW_i, dNc_i))


def training_loss(net, p, N, tau, x0, dW, dNc, law_term=None):
    """Euler-simulate X forward with the net's controls and the empirical mean; return the mesh-scaled FBSNN loss
    L_loc, with interior terms weighted 1/tau.

    The driver is f = beta2 X + c_bar m, plus law_term(m) when given, with m the differentiable empirical mean. net is
    the network, a torch.nn.Module called as net(t, x) that returns (Y, Z, U); x0, dW and dNc are Torch tensors.
    Torch is not needed to import this module."""
    check_unit_horizon(p, N, tau)
    beta2, c_bar, G, G_bar = p["beta2"], p["c_bar"], p["G"], p["G_bar"]
    X = x0
    Ys, Zs, Us, Xs = [], [], [], [x0]
    for i in range(N):
        Yi, Zi, Ui = net(i / N, X)
        Ys.append(Yi)
        Zs.append(Zi)
        Us.append(Ui)
        X = forward_step(p, X, Yi, Zi, Ui, X.mean(), tau, dW[:, i:i + 1], dNc[:, i:i + 1])
        Xs.append(X)
    YN, _, _ = net(1.0, X)
    Ys.append(YN)
    gN = G * X + G_bar * X.mean()
    loss = ((YN - gN) ** 2).mean()
    w = 1.0 / tau
    for i in range(N):
        mi = Xs[i].mean()
        fi = beta2 * Xs[i] + c_bar * mi
        if law_term is not None:
            fi = fi + law_term(mi)
        Yprop = Ys[i] - fi * tau + Zs[i] * dW[:, i:i + 1] + Us[i] * dNc[:, i:i + 1]
        loss = loss + w * ((Ys[i + 1] - Yprop) ** 2).mean()
    return loss


def perturb_paths(ex, mode, eps, N, tau):
    """X, Y, Z and the martingale Mh of the candidate Theta_pi + eps*(adapted field); each of X, Y, Z and M is
    perturbed when mode names it or is all. The U-perturbation is left to the caller; ex is not modified."""
    X, Y, Z = ex["X"], ex["Y"], ex["Z"]   # every update below rebinds
    Mh = np.zeros((X.shape[0], N + 1))
    idx = np.arange(N + 1) / N
    if mode in ("X", "all"):
        X = X + eps * (np.sin(X) + idx[None, :])
    if mode in ("Y", "all"):
        Y = Y + eps * (np.cos(Y) + idx[None, :])
    if mode in ("Z", "all"):
        Z = Z + eps * (np.cos(ex["X"][:, :N]) + 0.5)
    if mode in ("M", "all"):
        dW = ex["dW"]
        Mh[:, 1:] = np.cumsum(eps * (dW * dW - tau) / np.sqrt(2.0 * tau), axis=1)
    return X, Y, Z, Mh


def perturb(ex, mode, eps, N, tau):
    """Candidate Theta_pi + eps*(adapted smooth field) as Xh, Yh, Zh, Uh, Mh; deterministic given ex, which is not
    modified. U is perturbed by the adapted field sin X + 1/2.

    Args:
        mode: X, Y, Z, U, M or all.
        tau: the Euler step T/N.
    """
    if mode not in ("X", "Y", "Z", "U", "M", "all"):
        raise ValueError(f"linear.perturb: unknown mode {mode!r} "
                         f"(choose from X, Y, Z, U, M, all)")
    X, Y, Z, Mh = perturb_paths(ex, mode, eps, N, tau)
    U = ex["U"]
    if mode in ("U", "all"):
        U = U + eps * (np.sin(ex["X"][:, :N]) + 0.5)
    return X, Y, Z, U, Mh


def _law(ex, Xh, particle_law):
    """Mean-field law baseline for the estimator.

    Args:
        particle_law: True uses the raw particle mean; False adds the sample mean of Xh - X to the exact reference mean.
    """
    if particle_law:
        return Xh.mean(axis=0)
    return ex["m"] + (Xh.mean(axis=0) - ex["X"].mean(axis=0))


def estimators(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau, particle_law=False):
    """E_pi and local R_pi of the candidate, from fbsdej_certify.estimator.certify with the linear model and the law
    mean of _law."""
    out = _certify(_linear_model(p), Xh, Yh, Zh, Uh, Mh, ex["dW"], ex["dNc"],
                   tau, N, xi0=ex["X"][:, 0], law=_law(ex, Xh, particle_law))
    return out["Epi"], out["Rpi"]


def true_error(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau):
    """D_pi of the candidate against the exact Euler tuple ex (M^pi = 0), from fbsdej_certify.estimator.dpi."""
    return _dpi(Xh, Yh, Zh, Uh, Mh, ex["X"], ex["Y"], ex["Z"], ex["U"],
                p["nu1"], tau, N)


def score_E(cand, frozen, md, scoring_model=_linear_model):
    """The estimator channels of a candidate rolled out on the samples md, with the law mean frozen at
    frozen.stats["mX"] and the martingale of the candidate zero. scoring_model(md.params) is the estimator's model."""
    Mh = np.broadcast_to(0.0, (cand.Xh.shape[0], md.N + 1))
    _rhoX, _rhoY, rX0, rYT, CX, CY = EST.residuals(
        scoring_model(md.params), cand.Xh, cand.Yh, cand.Zh, cand.Uh, Mh, md.dW, md.dNc, md.tau, md.N,
        np.asarray(md.x0).ravel(), np.asarray(frozen.stats["mX"], dtype=float))
    return split_sample.channels(rX0, rYT, CX, CY)


def true_D(cand, exact, md):
    """D_pi of a candidate rolled out on the samples md against the exact tuple built on the same driving inputs."""
    Mh = np.broadcast_to(0.0, (cand.Xh.shape[0], md.N + 1))
    return float(true_error(md.params, exact, cand.Xh, cand.Yh, cand.Zh, cand.Uh, Mh, md.N, md.tau))


def build_discrete(p, N, tau, dW, dNc, x0):
    """Exact discrete Euler tuple on N steps of size tau with given increments dW, dNc of shape (paths, N) and
    initial condition x0: the dict of

        X, Y        arrays of shape (paths, N + 1);
        Z, U        the deterministic integrands as read-only (paths, N) views of one length-N vector each;
        dW, dNc     the inputs, shape (paths, N);
        A, m, C     the arrays of shape (N + 1,) from solve_deterministic;
        picard      the Picard diagnostics of that solve."""
    A, m, C, picard = solve_deterministic(p, N, tau)
    beta1, sig0, h0, a_bar = p["beta1"], p["sig0"], p["h0"], p["a_bar"]
    sig_i = sig0 / (1.0 + beta1 * A[1:])
    h_i = h0 / (1.0 + beta1 * A[1:])
    n = dW.shape[0]
    # The integrands are deterministic: read-only (n, N) views of one length-N vector each.
    Z = np.broadcast_to(A[1:] * sig_i, (n, N))
    U = np.broadcast_to(A[1:] * h_i, (n, N))
    X = np.zeros((n, N + 1))
    X[:, 0] = x0
    for i in range(N):
        Yi = A[i] * X[:, i] + C[i]
        bi = a_bar * m[i] - beta1 * Yi
        X[:, i + 1] = X[:, i] + bi * tau + sig_i[i] * dW[:, i] + h_i[i] * dNc[:, i]
    Y = A[None, :] * X + C[None, :]
    return dict(A=A, m=m, C=C, X=X, Y=Y, Z=Z, U=U, dW=dW, dNc=dNc, picard=picard)


def interior_matrix(b1, b2, a_bar, c_bar, c_G):
    """The scalar benchmark's symmetric 2x2 dissipation matrix M.

    The matrix of Remark D.1 for the means (G E dX, G^* E dY), with kappa_F = b1 and
    kappa_B = b2: diagonal (kappa_B + c_bar, kappa_F), off-diagonal -|a_bar| sqrt(c_G) / 2.
    """
    off = -abs(a_bar) * np.sqrt(c_G) / 2.0
    return np.array([[b2 + c_bar, off], [off, b1]])


def interior_floor(b1, b2, a_bar, c_bar, c_G):
    """Common coercivity floor min(eig_min(M), b1, b2) of the scalar benchmark's 2x2 dissipation matrix M.

    Remark D.1 gives beta1 = min(kappa_F, lambda_min(M)) and
    beta2 = min(kappa_B, lambda_min(M)) when M is positive definite; this is the smaller of the two.
    """
    M = interior_matrix(b1, b2, a_bar, c_bar, c_G)
    return min(float(np.linalg.eigvalsh(M).min()), b1, b2)
