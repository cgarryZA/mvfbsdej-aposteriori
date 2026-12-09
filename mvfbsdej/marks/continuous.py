"""Continuous-mark scalar monotone MV-FBSDEJ benchmark on E = [0,1] with nu(de) = Lambda de and a cosine-basis U-field."""
import numpy as np

from mvfbsdej.marks import features
from mvfbsdej.marks.features import phi

DEFAULT = dict(features.MODEL, Lambda=1.0)
J = 4
CHI = np.array([1.0, 0.5, 0.0, 0.0])


def _draw_marks(rng, lam, tau, n_paths, N):
    """Per-cell compensated feature sums S[n, N, J] of the marked Poisson drive: sums of phi_j over the cell's marks,
    less the compensator tau * lam of the constant feature phi_0 (the other features integrate to zero)."""
    K = rng.poisson(lam * tau, size=(n_paths, N))
    S = np.zeros((n_paths, N, J))
    total = int(K.sum())
    if total:
        e = rng.uniform(size=total)
        flat = np.repeat(np.arange(n_paths * N), K.reshape(-1))
        cells = S.reshape(-1, J)        # a view of S: one row per (path, step)
        for j in range(J):
            cells[:, j] = np.bincount(flat, weights=phi(j, e), minlength=n_paths * N)
    S[:, :, 0] -= tau * lam
    return S


def simulate_exact(p, N, tau, n_paths, rng):
    """Exact discrete Euler tuple along simulated (W, marked-N) paths (see features.exact_tuple)."""
    dW = rng.normal(0.0, np.sqrt(tau), size=(n_paths, N))
    S = _draw_marks(rng, p["Lambda"], tau, n_paths, N)
    return features.exact_tuple(p, N, tau, CHI, dW, S, rng)


def perturb(ex, mode, eps, N, tau):
    """Candidate Theta_pi + eps*(adapted field) as Xh, Yh, Zh, Uc, Mh; modes X, Y, Z, Uon, Uoff, M or all."""
    return features.perturb(ex, mode, eps, N, tau, chi=CHI)


def estimators(p, ex, Xh, Yh, Zh, Uc, Mh, N, tau):
    """E_pi and its channel split for a candidate with basis-coefficient U-field."""
    return features.estimators(p, ex, Xh, Yh, Zh, Uc, Mh, N, tau, chi=CHI)


def true_error(p, ex, Xh, Yh, Zh, Uc, Mh, N, tau):
    """D_pi against the exact tuple, with the U-slot in the L^2(nu) norm Lambda * |dU coef|^2: the cosine features
    are orthonormal in L^2([0, 1]), so their Gram matrix under nu = Lambda de is Lambda I."""
    return features.true_error(ex, Xh, Yh, Zh, Uc, Mh, N, tau, p["Lambda"] * np.eye(J))
