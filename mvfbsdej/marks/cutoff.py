"""Infinite-activity continuous-mark scalar MV-FBSDEJ benchmark with weighted cosine features and mark measure
nu(de) = Lambda e^{-2} de on the marks e in (0,1], whose density is singular at e = 0."""
import numpy as np
from scipy.special import sici

from mvfbsdej.marks import features
from mvfbsdej.marks.features import phi

# p["eps"] is the truncation level: the marks in (0, eps] are dropped (or, in the completed drive, replaced by
# their Gaussian completion). It is unrelated to the perturbation amplitude of perturb, written amp below.
DEFAULT = dict(features.MODEL, Lambda=1.0, eps=1e-3)
J = 4
CHI = np.array([1.0, 0.5, 0.0, 0.0])


def estimators(p, ex, Xh, Yh, Zh, Uc, Mh, N, tau):
    """E_pi and its channel split for a candidate, scored on the feature sums the tuple was propagated with."""
    return features.estimators(p, ex, Xh, Yh, Zh, Uc, Mh, N, tau, chi=CHI)


def q(j, e):
    """Weighted feature q_j = e*phi_j, orthogonal in L^2(nu) with Gram Lambda*I."""
    return e * phi(j, e)


def tail_gram(cut, lam):
    """Tail Gram matrix Sigma(cut)_{jl} = int_0^cut q_j q_l nu(de) below the truncation level cut, shape (J, J)."""
    S = np.empty((J, J))
    for j in range(J):
        for k in range(J):
            if j == 0 and k == 0:
                v = cut
            elif j == 0 or k == 0:
                kk = max(j, k)
                v = np.sqrt(2.0) * np.sin(kk * np.pi * cut) / (kk * np.pi)
            elif j == k:
                v = cut + np.sin(2 * j * np.pi * cut) / (2 * j * np.pi)
            else:
                d, s2 = j - k, j + k
                v = (np.sin(d * np.pi * cut) / (d * np.pi)
                     + np.sin(s2 * np.pi * cut) / (s2 * np.pi))
            S[j, k] = lam * v
    return S


def gram(cut, lam):
    """Feature Gram int_cut^1 q_j q_l nu(de) of the drive truncated at level cut: Lambda*I minus the tail Gram.

    For cut > 1/2 it is integrated directly over the retained band: phi_j(1 - e) = (-1)^j phi_j(e), so the band
    (cut, 1] gives (-1)^(j+l) times the tail Gram of 1 - cut, which vanishes exactly at cut = 1.
    """
    if cut > 0.5:
        sign = (-1.0) ** np.add.outer(np.arange(J), np.arange(J))
        return sign * tail_gram(1.0 - cut, lam)
    return lam * np.eye(J) - tail_gram(cut, lam)


def _truncated_compensator(cut, lam):
    """Compensator c_j = int_cut^1 q_j(e) nu(de) above the truncation level cut, shape (J,), in closed form.

    The integrand is Lambda phi_j(e) / e, so c_0 = Lambda log(1/cut) and c_j = sqrt(2) Lambda (Ci(j pi) - Ci(j pi cut))
    for j > 0, with Ci the cosine integral.
    """
    c = np.empty(J)
    c[0] = lam * np.log(1.0 / cut)
    j = np.arange(1, J)
    c[1:] = np.sqrt(2.0) * lam * (sici(j * np.pi)[1] - sici(j * np.pi * cut)[1])
    return c


def _draw_band(rng, lo_mark, hi_mark, lam, tau, n_paths, N):
    """Raw feature sums S[n, N, J] of the marks in the band (lo_mark, hi_mark], drawn in path chunks."""
    chunk = 20_000
    a, b = 1.0 / lo_mark, 1.0 / hi_mark
    rate = lam * (a - b)
    S = np.empty((n_paths, N, J))
    for lo in range(0, n_paths, chunk):
        hi = min(lo + chunk, n_paths)
        K = rng.poisson(rate * tau, size=(hi - lo, N))
        total = int(K.sum())
        block = np.zeros(((hi - lo) * N, J))
        if total:
            u = rng.uniform(size=total)
            e = 1.0 / (a - u * (a - b))
            flat = np.repeat(np.arange((hi - lo) * N), K.reshape(-1))
            for j in range(J):
                block[:, j] = np.bincount(flat, weights=q(j, e),
                                          minlength=(hi - lo) * N)
        S[lo:hi] = block.reshape(hi - lo, N, J)
    return S


def _draw_marks(rng, cut, lam, tau, n_paths, N):
    """Pre-compensated truncated feature sums: band (cut, 1] minus tau*c(cut)."""
    return (_draw_band(rng, cut, 1.0, lam, tau, n_paths, N)
            - tau * _truncated_compensator(cut, lam)[None, None, :])


def _completion_factor(sig, rtol=1e-10):
    """Factor B with B @ B.T = sym(sig) for the Gaussian tail completion; negative eigenvalues within
    rtol*max(lambda_max, 0) are clipped, larger ones raise, so the zero matrix is accepted and -I is not."""
    sig = 0.5 * (sig + sig.T)
    w, V = np.linalg.eigh(sig)
    if w[0] < -rtol * max(w[-1], 0.0):
        raise ValueError(
            f"marks.cutoff: tail covariance is not positive semidefinite within rtol={rtol:g} "
            f"(lambda_min={w[0]:.3e}, lambda_max={w[-1]:.3e}).")
    return V * np.sqrt(np.clip(w, 0.0, None))


def simulate_exact(p, N, tau, n_paths, rng, drive="completed"):
    """Exact discrete Euler tuple along simulated (W, truncated-marked-N) paths.

    Args:
        drive: "completed" adds the Gaussian completion of the (0, eps] channel; "truncated" keeps the bare truncated drive.
    """
    if drive not in ("completed", "truncated"):
        raise ValueError(f"marks.cutoff.simulate_exact: unknown drive {drive!r}")
    lam, cut = p["Lambda"], p["eps"]
    dW = rng.normal(0.0, np.sqrt(tau), size=(n_paths, N))
    S = _draw_marks(rng, cut, lam, tau, n_paths, N)
    if drive == "completed":
        B = _completion_factor(tail_gram(cut, lam))
        S = S + np.sqrt(tau) * rng.normal(size=(n_paths, N, J)) @ B.T
    return features.exact_tuple(p, N, tau, CHI, dW, S, rng)


def perturb(ex, mode, amp, N, tau):
    """Candidate Theta_pi + amp*(adapted field) as Xh, Yh, Zh, Uc, Mh; modes X, Y, Z, Uon, Uoff, M or all."""
    return features.perturb(ex, mode, amp, N, tau, chi=CHI)


def true_error(p, ex, Xh, Yh, Zh, Uc, Mh, N, tau, measure="full"):
    """D_pi against the exact tuple.

    Args:
        measure: "full" scores the U-slot with Gram Lambda*I; "matched" with the truncated Gram Lambda*I - Sigma(eps).
    """
    if measure == "full":
        Gm = p["Lambda"] * np.eye(J)
    elif measure == "matched":
        Gm = gram(p["eps"], p["Lambda"])
    else:
        raise ValueError(f"marks.cutoff.true_error: unknown measure {measure!r}")
    return features.true_error(ex, Xh, Yh, Zh, Uc, Mh, N, tau, Gm)
