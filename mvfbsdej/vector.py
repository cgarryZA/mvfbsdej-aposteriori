"""Vector/matrix rank-case MV-FBSDEJ benchmark with coupling matrix G in R^{m x n}."""
import numpy as np

from mvfbsdej.util import safe_ratio

DEFAULT = dict(T=1.0, beta1=1.0, beta2=1.0, nu1=1.0, x0_std=1.0, mv=0.15)

DIRECTIONAL_MODES = ("Xran", "Xker", "Yran", "Yker")


def make_case(case):
    """Parameter dictionary of a rank case "m<n", "m=n" or "m>n": the DEFAULT fields plus n, m, d, G, Sig0, H0, B0,
    F0, Gbar and the initial mean x0m, with the mean-field coupling scale DEFAULT["mv"]."""
    mv = DEFAULT["mv"]
    d = 1
    if case == "m<n":
        n, m = 2, 1
        G = np.array([[1.0, 0.5]])
    elif case == "m=n":
        n, m = 2, 2
        G = np.array([[1.0, 0.3], [0.2, 1.0]])
    elif case == "m>n":
        n, m = 1, 2
        G = np.array([[1.0], [0.5]])
    else:
        raise ValueError(case)
    Sig0 = 0.5 * np.ones((n, d))
    H0 = 0.5 * np.ones(n)
    B0 = mv * (np.linalg.pinv(G) @ G)
    F0 = mv * G
    Gbar = mv * G
    x0m = np.zeros(n)
    return dict(DEFAULT, n=n, m=m, d=d, G=G, Sig0=Sig0, H0=H0, B0=B0, F0=F0, Gbar=Gbar, x0m=x0m)


def case_diagnostics(p):
    """Dimensions, rank, conditioning and projector residual for the coupling matrix of a rank case p."""
    n, m, d, G, B0 = p["n"], p["m"], p["d"], p["G"], p["B0"]
    sv = np.linalg.svd(G, compute_uv=False)
    rank = int(np.linalg.matrix_rank(G))
    smin = float(sv.min())
    cond = float(safe_ratio(float(sv.max()), smin))
    P = np.linalg.pinv(G) @ G
    proj_err = float(np.linalg.norm(P @ P - P))
    b0_proj = bool(np.allclose(B0 @ (np.eye(n) - P), 0.0, atol=1e-10))
    return dict(n=int(n), m=int(m), d=int(d), rank_G=rank,
                singular_values=[float(s) for s in sv],
                condition_number=cond, projector_error=proj_err,
                B0_projected=b0_proj)


PICARD_MAX_ITERS = 80
# The largest change of the mean path in the last Picard sweep that solve_deterministic accepts.
PICARD_TOL = 1e-13


def solve_deterministic(p, N, tau):
    """A_i (matrix Riccati), m_i and C_i of the exact discrete vector solution."""
    n, m, G, B0, F0, Gbar = p["n"], p["m"], p["G"], p["B0"], p["F0"], p["Gbar"]
    b1, b2 = p["beta1"], p["beta2"]
    Im = np.eye(m)
    A = np.zeros((N + 1, m, n))
    A[N] = G
    for i in range(N - 1, -1, -1):
        A[i] = np.linalg.solve(Im + b1 * tau * A[i + 1] @ G.T,
                               A[i + 1] + b2 * tau * G)
    mm = np.zeros((N + 1, n))
    C = np.zeros((N + 1, m))
    mm[0] = p["x0m"]
    resid = np.inf
    n_iter = 0
    tol = PICARD_TOL
    for _ in range(PICARD_MAX_ITERS):
        n_iter += 1
        C[N] = Gbar @ mm[N]
        for i in range(N - 1, -1, -1):
            rhs = (A[i + 1] @ B0 + F0) @ mm[i] * tau + C[i + 1]
            C[i] = np.linalg.solve(Im + b1 * tau * A[i + 1] @ G.T, rhs)
        mm_prev = mm.copy()
        for i in range(N):
            Yi = A[i] @ mm[i] + C[i]
            mm[i + 1] = mm[i] + (B0 @ mm[i] - b1 * G.T @ Yi) * tau
        resid = float(np.max(np.abs(mm - mm_prev)))
        if resid < tol:
            break
    if not (resid < tol):
        raise RuntimeError(
            f"solve_deterministic Picard did not converge: residual={resid:.3e} "
            f">= {tol:.1e} after {n_iter} iterations (N={N})")
    return A, mm, C, dict(resid=resid, iters=n_iter, tol=tol)


def simulate_exact(p, N, tau, n_paths, rng):
    if tau <= 0.0:
        raise ValueError(f"simulate_exact: tau must be > 0 (got {tau})")
    if N < 1:
        raise ValueError(f"simulate_exact: N must be >= 1 (got {N})")
    if p["nu1"] < 0.0:
        raise ValueError(f"simulate_exact: jump intensity nu1 must be >= 0 (got {p['nu1']})")
    n, m, d, G = p["n"], p["m"], p["d"], p["G"]
    Sig0, H0, B0, x0m = p["Sig0"], p["H0"], p["B0"], p["x0m"]
    b1 = p["beta1"]
    A, mm, C, picard_diag = solve_deterministic(p, N, tau)
    In = np.eye(n)
    sig = np.zeros((N, n, d))
    hh = np.zeros((N, n))
    worst_cond = 0.0
    for i in range(N):
        K = In + b1 * G.T @ A[i + 1]
        worst_cond = max(worst_cond, float(np.linalg.cond(K)))
        sig[i] = np.linalg.solve(K, Sig0)
        hh[i] = np.linalg.solve(K, H0)
    Z = np.einsum("imn,ind->imd", A[1:], sig)
    U = np.einsum("imn,in->im", A[1:], hh)
    dW = rng.normal(0.0, np.sqrt(tau), size=(n_paths, N, d))
    dNc = (rng.poisson(p["nu1"] * tau, size=(n_paths, N)).astype(float)
           - p["nu1"] * tau)
    X = np.zeros((n_paths, N + 1, n))
    X[:, 0, :] = x0m + p["x0_std"] * rng.normal(size=(n_paths, n))
    for i in range(N):
        Yi = np.einsum("mn,pn->pm", A[i], X[:, i, :]) + C[i]
        bi = (B0 @ mm[i]) - b1 * np.einsum("nm,pm->pn", G.T, Yi)
        diff = (bi * tau
                + np.einsum("nd,pd->pn", sig[i], dW[:, i, :])
                + hh[i][None, :] * dNc[:, i][:, None])
        X[:, i + 1, :] = X[:, i, :] + diff
    Y = np.einsum("imn,pin->pim", A, X) + C[None, :, :]
    # Deterministic integrands: read-only pathwise views of Z and U.
    Zp = np.broadcast_to(Z[None], (n_paths, N, m, d))
    Up = np.broadcast_to(U[None], (n_paths, N, m))
    return dict(A=A, mm=mm, C=C, X=X, Y=Y, Z=Zp, U=Up,
                dW=dW, dNc=dNc, tau=tau, worst_cond_solve=worst_cond, picard=picard_diag)


def rank_projectors(G):
    """(P_ran_n, P_ker_n, P_ran_m, P_ker_m): projectors of the X-side and Y-side splittings; a trivial kernel gives a zero projector."""
    n, m = G.shape[1], G.shape[0]
    Pn = np.linalg.pinv(G) @ G
    Pm = G @ np.linalg.pinv(G)
    return Pn, np.eye(n) - Pn, Pm, np.eye(m) - Pm


def _directional_field(ex, mode, P):
    """Raw directional field of mode, projected onto P."""
    N = ex["X"].shape[1] - 1
    tt = (np.arange(N + 1) / N)[None, :, None]
    raw = np.sin(ex["X"]) + tt if mode.startswith("X") else np.cos(ex["Y"]) + tt
    return raw @ P.T


def _directional_projector(mode, G):
    Pn_ran, Pn_ker, Pm_ran, Pm_ker = rank_projectors(G)
    return {"Xran": Pn_ran, "Xker": Pn_ker, "Yran": Pm_ran, "Yker": Pm_ker}[mode]


def directional_peak(ex_cal, mode, G):
    """sqrt(max_i E|d_i|^2) of the projected direction on a calibration batch. A caller turns it into the frozen
    scale eps / peak of amplitude eps, which perturb applies unchanged to the scoring batch (dir_scale)."""
    d = _directional_field(ex_cal, mode, _directional_projector(mode, G))
    return float(np.sqrt(np.max(np.mean((d ** 2).sum(axis=-1), axis=0))))


def perturb(ex, mode, eps, G=None, dir_scale=None):
    """Perturbed tuple; directional modes take the frozen scale from directional_peak."""
    if mode not in ("X", "Y", "Z", "U", "M", "all") + DIRECTIONAL_MODES:
        raise ValueError(f"perturb: unknown mode {mode!r}")
    X, Y, Z, U = ex["X"], ex["Y"], ex["Z"], ex["U"]   # every update below rebinds; ex is not modified
    p_, M1, _ = X.shape
    m = Y.shape[2]
    N = M1 - 1
    Mh = np.zeros((p_, N + 1, m))
    tt = (np.arange(N + 1) / N)[None, :, None]
    if mode in ("X", "all"):
        X = X + eps * (np.sin(X) + tt)
    if mode in ("Y", "all"):
        Y = Y + eps * (np.cos(Y) + tt)
    if mode in ("Z", "all"):
        Z = Z + eps * (np.cos(ex["X"][:, :N, :1, None]) + 0.5)
    if mode in ("U", "all"):
        U = U + eps * (np.sin(ex["X"][:, :N, :1]) + 0.5)
    if mode in ("M", "all"):
        dW = ex["dW"]
        d = dW.shape[2]
        tau = ex["tau"]
        dWk = dW[:, :, np.arange(m) % d]
        Mh[:, 1:, :] = np.cumsum(eps * (dWk * dWk - tau) / np.sqrt(2.0 * tau), axis=1)
    if mode in DIRECTIONAL_MODES:
        if G is None or dir_scale is None:
            raise ValueError(f"mode {mode!r} needs G and a calibration dir_scale")
        d = dir_scale * _directional_field(ex, mode, _directional_projector(mode, G))
        if mode.startswith("X"):
            X = X + d
        else:
            Y = Y + d
    return X, Y, Z, U, Mh


def trivial_direction(mode, G):
    """True when mode addresses a zero-dimensional subspace of G."""
    r = int(np.linalg.matrix_rank(G))
    m, n = G.shape
    return (mode == "Xker" and r == n) or (mode == "Yker" and r == m)


def residuals(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau, *, mhat):
    """Vector forward, backward, initial and terminal residuals of a candidate tuple.

    Args:
        mhat: scored E[X] path, shape (N+1, n).
    """
    if tau <= 0.0:
        raise ValueError(f"residuals: tau must be > 0 (got {tau})")
    if N < 1:
        raise ValueError(f"residuals: N must be >= 1 (got {N})")
    G, Sig0, H0, B0, F0, Gbar = p["G"], p["Sig0"], p["H0"], p["B0"], p["F0"], p["Gbar"]
    b1, b2 = p["beta1"], p["beta2"]
    dW, dNc = ex["dW"], ex["dNc"]
    mhat = np.asarray(mhat, dtype=float)
    bhat = (np.einsum("nk,ik->in", B0, mhat[:N])[None]
            - b1 * np.einsum("nm,pim->pin", G.T, Yh[:, :N, :]))
    sighat = Sig0[None, None] - b1 * np.einsum("nm,pimd->pind", G.T, Zh)
    hhat = H0[None, None] - b1 * np.einsum("nm,pim->pin", G.T, Uh)
    fhat = (b2 * np.einsum("mn,pin->pim", G, Xh[:, :N, :])
            + np.einsum("mn,in->im", F0, mhat[:N])[None])
    dX = Xh[:, 1:, :] - Xh[:, :N, :]
    rhoX = (dX - bhat * tau
            - np.einsum("pind,pid->pin", sighat, dW)
            - hhat * dNc[:, :, None])
    dY = Yh[:, 1:, :] - Yh[:, :N, :]
    rhoY = (dY + fhat * tau
            - np.einsum("pimd,pid->pim", Zh, dW)
            - Uh * dNc[:, :, None]
            - (Mh[:, 1:, :] - Mh[:, :N, :]))
    rX0 = Xh[:, 0, :] - ex["X"][:, 0, :]
    rYT = Yh[:, N, :] - (np.einsum("mn,pn->pm", G, Xh[:, N, :]) + Gbar @ mhat[N])
    CX = np.cumsum(rhoX, axis=1)
    CY = np.cumsum(rhoY, axis=1)
    return rhoX, rhoY, rX0, rYT, CX, CY


def estimators(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau, *, mhat):
    """E_pi and R_pi reductions for a vector candidate.

    Args:
        mhat: scored E[X] path, shape (N+1, n).
    """
    rhoX, rhoY, rX0, rYT, CX, CY = residuals(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau, mhat=mhat)
    sq = lambda a, ax: (a ** 2).sum(axis=ax)
    E_rX0 = float(np.mean(sq(rX0, 1)))
    E_rYT = float(np.mean(sq(rYT, 1)))
    ECX = np.mean((CX ** 2).sum(axis=2), axis=0)
    ECY = np.mean((CY ** 2).sum(axis=2), axis=0)
    Epi = E_rX0 + E_rYT + float(ECX.max()) + float(ECY.max())
    Rpi = (E_rX0 + E_rYT
           + float(np.mean((rhoX ** 2).sum(2), 0).sum()) / tau
           + float(np.mean((rhoY ** 2).sum(2), 0).sum()) / tau)
    return Epi, Rpi


def true_error(p, ex, Xh, Yh, Zh, Uh, Mh, N, tau):
    nu1 = p["nu1"]
    dX = float(np.max(np.mean(((Xh - ex["X"]) ** 2).sum(2), 0)))
    dY = float(np.max(np.mean(((Yh - ex["Y"]) ** 2).sum(2), 0)))
    dZ = float((tau * np.mean(((Zh - ex["Z"]) ** 2).sum((2, 3)), 0)).sum())
    dU = float((tau * nu1 * np.mean(((Uh - ex["U"]) ** 2).sum(2), 0)).sum())
    dM = float(np.mean((Mh[:, N, :] ** 2).sum(1)))
    return dX + dY + dZ + dU + dM
