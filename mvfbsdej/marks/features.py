"""The model coefficients, exact tuple, estimator and perturbation shared by the feature-mark benchmarks: jump
integrands given as coefficients on J compensated mark features, the driver's mark profile entering through the
coefficient vector chi."""
import numpy as np

from fbsdej_certify import estimator as EST
from mvfbsdej.linear.model import DEFAULT, perturb_paths, solve_deterministic

# Coefficients common to the feature-mark benchmarks: those of the scalar benchmark without its jump intensity nu1,
# which each mark benchmark replaces by the parameters of its mark measure.
MODEL = {k: v for k, v in DEFAULT.items() if k != "nu1"}
MODES = ("X", "Y", "Z", "Uon", "Uoff", "M", "all")


def cdN(ucoef, S):
    """Compensated jump integral of ucoef[..., J] against the pre-compensated feature sums S[n, N, J], per (path, cell)."""
    return np.einsum("...j,...j->...", ucoef, S)


def exact_tuple(p, N, tau, chi, dW, S, rng):
    """Exact discrete Euler tuple driven by the Brownian increments dW (n, N) and the compensated feature sums
    S (n, N, J), with x0 drawn from rng.

    Returns:
        A, m, C (N+1,); X, Y (n, N+1); Z (n, N); ucoef (N, J); dW (n, N); S (n, N, J).
    """
    n_paths = dW.shape[0]
    A, m, C, _ = solve_deterministic(p, N, tau)
    beta1, sig0, h0, a_bar = p["beta1"], p["sig0"], p["h0"], p["a_bar"]
    sig_i = sig0 / (1.0 + beta1 * A[1:])
    eta_i = h0 / (1.0 + beta1 * A[1:])
    u_i = A[1:] * eta_i
    Z = np.broadcast_to(A[1:] * sig_i, (n_paths, N))  # deterministic: a read-only view
    ucoef = u_i[:, None] * chi[None, :]
    hcoef = eta_i[:, None] * chi[None, :]
    X = np.zeros((n_paths, N + 1))
    X[:, 0] = p["x0_mean"] + p["x0_std"] * rng.normal(size=n_paths)
    jumpX = cdN(hcoef[None, :, :], S)
    for i in range(N):
        Yi = A[i] * X[:, i] + C[i]
        bi = a_bar * m[i] - beta1 * Yi
        X[:, i + 1] = X[:, i] + bi * tau + sig_i[i] * dW[:, i] + jumpX[:, i]
    Y = A[None, :] * X + C[None, :]
    return dict(A=A, m=m, C=C, X=X, Y=Y, Z=Z, ucoef=ucoef, dW=dW, S=S)


def oracle_law(ex, Xh):
    """Oracle control-variate law baseline."""
    return ex["m"] + (Xh.mean(axis=0) - ex["X"].mean(axis=0))


def estimators(p, ex, Xh, Yh, Zh, Uc, Mh, N, tau, *, chi):
    """E_pi and its channel split for a candidate with coefficient U-field Uc, scored on the feature sums ex["S"] the
    tuple was propagated with; chi is the forward jump profile."""
    beta1, beta2, sig0, h0 = p["beta1"], p["beta2"], p["sig0"], p["h0"]
    a_bar, c_bar, G, G_bar = p["a_bar"], p["c_bar"], p["G"], p["G_bar"]
    law = oracle_law(ex, Xh)
    b = a_bar * law[:N][None, :] - beta1 * Yh[:, :N]
    f = beta2 * Xh[:, :N] + c_bar * law[:N][None, :]
    sig = sig0 - beta1 * Zh
    hcoef = h0 * chi[None, None, :] - beta1 * Uc
    rhoX = np.diff(Xh, axis=1) - b * tau - sig * ex["dW"] - cdN(hcoef, ex["S"])
    rhoY = (np.diff(Yh, axis=1) + f * tau - Zh * ex["dW"] - cdN(Uc, ex["S"])
            - np.diff(Mh, axis=1))
    rX0 = Xh[:, 0] - ex["X"][:, 0]
    rYT = Yh[:, N] - (G * Xh[:, N] + G_bar * law[N])
    out = EST.epi_from_bridges(np.cumsum(rhoX, axis=1), np.cumsum(rhoY, axis=1), rX0, rYT)
    return dict(Epi=out["Epi"], E_X0=out["rX0"], E_YT=out["rYT"], E_CX=out["CXmax"], E_CY=out["CYmax"])


def true_error(ex, Xh, Yh, Zh, Uc, Mh, N, tau, Gm):
    """D_pi against the exact tuple, the U-slot of the coefficient field Uc weighted by the feature Gram matrix Gm."""
    dX = Xh - ex["X"]
    dY = Yh - ex["Y"]
    dZ = Zh - ex["Z"]
    dU = Uc - ex["ucoef"][None, :, :]
    u_slot = float(np.sum(np.mean(np.einsum("npj,jl,npl->np", dU, Gm, dU), axis=0)))
    return (float(np.max(np.mean(dX ** 2, axis=0)))
            + float(np.max(np.mean(dY ** 2, axis=0)))
            + tau * float(np.sum(np.mean(dZ ** 2, axis=0)))
            + tau * u_slot
            + float(np.mean(Mh[:, N] ** 2)))


def phi(j, e):
    """Orthonormal cosine basis function phi_j of L^2([0,1], de)."""
    return np.ones_like(e) if j == 0 else np.sqrt(2.0) * np.cos(j * np.pi * e)


def perturb(ex, mode, eps, N, tau, *, chi):
    """Candidate Theta_pi + eps*(adapted field) as Xh, Yh, Zh, Uc, Mh with Uc[n, N, J] the U-coefficients; deterministic
    given ex, which is not modified. Uon perturbs U along the forward profile chi, Uoff along the third feature, both by
    the adapted field sin X + 1/2; all perturbs every channel, Uon and Uoff included.

    Args:
        mode: X, Y, Z, Uon, Uoff, M or all.
    """
    if mode not in MODES:
        raise ValueError(f"perturb: unknown mode {mode!r}")
    n, J = ex["X"].shape[0], len(chi)
    X, Y, Z, Mh = perturb_paths(ex, mode, eps, N, tau)
    Uc = np.broadcast_to(ex["ucoef"][None, :, :], (n, N, J))
    if mode in ("Uon", "Uoff", "all"):
        field = np.sin(ex["X"][:, :N]) + 0.5
    if mode in ("Uon", "all"):
        Uc = Uc + eps * field[:, :, None] * chi[None, None, :]
    if mode in ("Uoff", "all"):
        off = np.zeros(J)
        off[2] = 1.0
        Uc = Uc + eps * field[:, :, None] * off[None, None, :]
    return X, Y, Z, Uc, Mh
