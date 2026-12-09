"""Exactly simulated infinite-activity, infinite-variation MV-FBSDEJ benchmark with symmetric NIG marks on disjoint types."""
import numpy as np

from mvfbsdej.marks import features

DEFAULT = dict(features.MODEL, alpha=1.0, delta=1.0)
J = 4
CHI = np.array([1.0, 0.7, 0.4, 0.0])
CHI = CHI / np.linalg.norm(CHI)


def estimators(p, ex, Xh, Yh, Zh, Uc, Mh, N, tau):
    """E_pi and its channel split for a candidate, scored on the feature sums the tuple was propagated with."""
    return features.estimators(p, ex, Xh, Yh, Zh, Uc, Mh, N, tau, chi=CHI)


def gram(p):
    """Feature Gram matrix: the identity scaled by the per-type energy."""
    return (p["delta"] / p["alpha"]) * np.eye(J)


def draw_features(rng, p, tau, n_paths, N):
    """Pre-compensated feature increments S[n, N, J] = int q_j dNtilde per cell, drawn exactly in law."""
    alpha, delta = p["alpha"], p["delta"]
    Z = rng.wald(delta * tau / alpha, (delta * tau) ** 2, size=(n_paths, N, J))
    return np.sqrt(Z) * rng.standard_normal(size=(n_paths, N, J))


def simulate_exact(p, N, tau, n_paths, rng):
    """Exact discrete Euler tuple along (W, exact-NIG) paths."""
    dW = rng.normal(0.0, np.sqrt(tau), size=(n_paths, N))
    S = draw_features(rng, p, tau, n_paths, N)
    return features.exact_tuple(p, N, tau, CHI, dW, S, rng)


def perturb(ex, mode, eps_amp, N, tau):
    """Candidate Theta_pi + eps_amp*(adapted field) with Uc[n, N, J] its U-coefficients; Uon shifts U by eps_amp*chi,
    Uoff by eps_amp along the fourth type, orthogonal to chi.

    The U modes deliberately differ from those of features.perturb, which the continuous and cutoff benchmarks use:
    as in the NIG section of the paper, the U shifts are constant rather than scaled by sin X + 1/2, the off-profile
    direction is the fourth type rather than the third feature, and "all" leaves the off-profile shift out.

    Args:
        mode: X, Y, Z, Uon, Uoff, M or all; all perturbs X, Y, Z, Uon and M, not Uoff.
    """
    if mode not in features.MODES:
        raise ValueError(f"marks.nig.perturb: unknown mode {mode!r}")
    X, Y, Z, Mh = features.perturb_paths(ex, mode, eps_amp, N, tau)
    Uc = np.broadcast_to(ex["ucoef"][None, :, :], (X.shape[0], N, J))
    if mode in ("Uon", "all"):
        Uc = Uc + eps_amp * CHI[None, None, :]
    if mode == "Uoff":
        off = np.zeros(J)
        off[3] = 1.0
        Uc = Uc + eps_amp * off[None, None, :]
    return X, Y, Z, Uc, Mh


def true_error(p, ex, Xh, Yh, Zh, Uc, Mh, N, tau):
    """D_pi against the exact tuple."""
    return features.true_error(ex, Xh, Yh, Zh, Uc, Mh, N, tau, gram(p))
