"""Discrete optimal control and the interacting-particle Euler reference for the LQ inventory benchmark.

The p-particle system couples through the empirical mean; with J_p = (1/p) 1 1^T it is an
ordinary FBSDE in R^p, and every squared norm here is normalised by p (a mean over
particles). The cost is :func:`mvfbsdej.lqinventory.model.control_cost`, without a factor 1/2; with the
convention u = -Y/R, Y is half the canonical adjoint of that cost.

Integrands are held in diagonal-plus-mean form: Z^{ab} = Zd^a delta_ab + Zc / p acts on the
increments as Zd^a dW^a + Zc mean_b dW^b. The Euler reference at step i uses the next-node
matrix A_{i+1} = P_{i+1} I + (Pi_{i+1} - P_{i+1}) J_p, so Zd = sigma P_{i+1} and
Zc = sigma (Pi_{i+1} - P_{i+1}), and likewise for U with delta; the jump intensity nu enters
only through the L^2(nu) norm of the tuple error.

Independent ensembles are the Monte Carlo replicates: particles within one ensemble are
dependent, so every expectation is a mean over ensembles of a mean over particles, and time
maxima are taken after that averaging.
"""
import numpy as np

from mvfbsdej.lqinventory import model


def control_riccati(p, N, tau):
    """Discrete-optimal Riccati S (fluctuation) and Sbar (mean), gains k, kbar and square-completion weights W, Wbar."""
    R = p["R"]
    a, ab = 1.0 - p["kappa"] * tau, 1.0 - (p["kappa"] + p["eta"]) * tau
    S, Sb = np.zeros(N + 1), np.zeros(N + 1)
    S[N], Sb[N] = p["QT"], p["QbarT"]
    for i in range(N, 0, -1):
        S[i - 1] = tau * p["Q"] + a * a * R * S[i] / (R + tau * S[i])
        Sb[i - 1] = tau * p["Qbar"] + ab * ab * R * Sb[i] / (R + tau * Sb[i])
    return dict(S=S, Sb=Sb, k=a * S[1:] / (R + tau * S[1:]), kb=ab * Sb[1:] / (R + tau * Sb[1:]),
                W=R + tau * S[1:], Wb=R + tau * Sb[1:])


def bound_constants(p, N, tau):
    """The constant of the estimator regret bound and the conditions under which it holds.

    sqrt(regret) <= sqrt(C_inv E) + sqrt(B) for a candidate with exact interacting forward recursion and initial
    state, with C_inv = 10 T w_max (1 + T Delta_k)^2 / R^2. It needs the Euler-FBSDE Riccati denominators D_i >= 1
    and, at every node 0 <= i <= N, Riccati values P_i, Pi_i >= 0 and forward factors phi_i in [0, 1].

    C_inv and the conditions on P, Pi and phi are those of Proposition 6.2(ii); D_i = 2 - phi_{i+1} is
    the denominator of its proof (Appendix D.3), and the 10 there bounds the backward residuals by
    10 E_pi.
    """
    P, Pi, _ = model.disc_riccati(p, N, tau)
    rc = control_riccati(p, N, tau)
    R, T, kap, eta = p["R"], N * tau, p["kappa"], p["eta"]
    dk = max(np.max(np.abs(rc["k"] - P[:-1] / R)), np.max(np.abs(rc["kb"] - Pi[:-1] / R)))
    w_max = max(rc["W"].max(), rc["Wb"].max())
    D = np.concatenate([1 + tau * kap + tau * P[1:] / R, 1 + tau * (kap + eta) + tau * Pi[1:] / R])
    phi = np.concatenate([1 - tau * (kap + P / R), 1 - tau * (kap + eta + Pi / R)])
    riccati_min = min(P.min(), Pi.min())
    return dict(Delta_k=float(dk), w_max=float(w_max),
                C_inv=float(10 * T * w_max * (1 + T * dk) ** 2 / R ** 2),
                min_D=float(D.min()), phi_min=float(phi.min()), phi_max=float(phi.max()),
                conditions_hold=bool(D.min() >= 1.0 and riccati_min >= 0.0
                                     and phi.min() >= 0.0 and phi.max() <= 1.0))


def baseline_B(p, N, tau, npart):
    """Exact regret B of the Euler-FBSDE feedback u = -(P X~ + Pi Xbar)/R, from closed second-moment recursions.

    npart = np.inf gives the population limit.
    """
    P, Pi, _ = model.disc_riccati(p, N, tau)
    rc = control_riccati(p, N, tau)
    R = p["R"]
    q = (p["sigma"] ** 2 + p["delta"] ** 2 * p["nu"]) * tau         # per-step noise variance
    inv = 0.0 if np.isinf(npart) else 1.0 / npart
    vf = (1.0 - inv) * p["x0_std"] ** 2                                # E mean_a (X^a - Xbar)^2
    vm = p["m0"] ** 2 + inv * p["x0_std"] ** 2                         # E Xbar^2
    B = 0.0
    for i in range(N):
        B += tau * (rc["W"][i] * (rc["k"][i] - P[i] / R) ** 2 * vf
                    + rc["Wb"][i] * (rc["kb"][i] - Pi[i] / R) ** 2 * vm)
        vf = (1.0 - tau * (p["kappa"] + P[i] / R)) ** 2 * vf + (1.0 - inv) * q
        vm = (1.0 - tau * (p["kappa"] + p["eta"] + Pi[i] / R)) ** 2 * vm + inv * q
    return float(B)


def regret_sq(X, u, tau, rc):
    """Square-completion regret of one ensemble: sum_i tau [W_i mean_a (u~ + k X~)^2 + Wbar_i (ubar + kbar Xbar)^2]."""
    Xb, ub = X[:, :-1].mean(0), u.mean(0)
    fl = np.mean((u - ub + rc["k"] * (X[:, :-1] - Xb)) ** 2, axis=0)
    mn = (ub + rc["kb"] * Xb) ** 2
    return float(np.sum(tau * (rc["W"] * fl + rc["Wb"] * mn)))


def closed_loop(p, N, tau, noise, field, mean_path=None):
    """Closed-loop rollout under u_i = -Y_i / R, with the ensemble's empirical mean in the drift.

    field(i, x) maps the ensemble state at node i to (Y, Zd, Ud); at i = N only Y is used.
    mean_path replaces the empirical mean by a frozen mean path (the split-sample evaluation).
    Returns X, Y of shape (particles, N + 1) and Zd, Ud of shape (particles, N).
    """
    dW, dNc = noise["dW"], noise["dNc"]
    n = dW.shape[0]
    X, Y = np.empty((n, N + 1)), np.empty((n, N + 1))
    Zd, Ud = np.empty((n, N)), np.empty((n, N))
    X[:, 0] = noise["x0"]
    for i in range(N + 1):
        y, z, u = field(i, X[:, i])
        Y[:, i] = y
        if i == N:
            break
        Zd[:, i], Ud[:, i] = z, u
        m = X[:, i].mean() if mean_path is None else mean_path[i]
        X[:, i + 1] = model.forward_step(p, X[:, i], y, m, tau, dW[:, i], dNc[:, i])
    return X, Y, Zd, Ud


def _affine_tuple(p, N, tau, noise, g, gb):
    """Closed-loop tuple of the affine feedback Y_i = g_i X~_i + gb_i Xbar_i, with the integrands of that Y (M = 0)."""
    def field(i, x):
        m = x.mean()
        y = g[i] * (x - m) + gb[i] * m
        if i == N:
            return y, None, None
        return y, np.full_like(x, p["sigma"] * g[i + 1]), np.full_like(x, p["delta"] * g[i + 1])

    X, Y, Zd, Ud = closed_loop(p, N, tau, noise, field)
    return dict(X=X, Y=Y, Zd=Zd, Ud=Ud, Zc=p["sigma"] * (gb[1:] - g[1:]), Uc=p["delta"] * (gb[1:] - g[1:]))


def reference(p, N, tau, noise):
    """The particle Euler-FBSDE solution: Y = P X~ + Pi Xbar and the next-node integrands sigma A_{i+1}, delta A_{i+1}."""
    P, Pi, _ = model.disc_riccati(p, N, tau)
    return _affine_tuple(p, N, tau, noise, P, Pi)


def optimal(p, N, tau, noise, rc):
    """The discrete-optimal policy u = -(k X~ + kbar Xbar) as a tuple: Y_i = R (k_i X~ + kbar_i Xbar), Y_N the terminal map."""
    R = p["R"]
    return _affine_tuple(p, N, tau, noise, np.append(R * rc["k"], p["QT"]), np.append(R * rc["kb"], p["QbarT"]))


def residual_moments(p, N, tau, noise, t, means=None):
    """Per-ensemble mean squares over particles of the boundary residuals and, at every node, of the cumulative and per-step backward residuals.

    means = (mX, mY) scores with frozen mean paths in place of the empirical means.
    """
    kap, eta, R = p["kappa"], p["eta"], p["R"]
    dW, dNc = noise["dW"], noise["dNc"]
    X, Y = t["X"], t["Y"]
    Xb, Yb = (X.mean(0), Y.mean(0)) if means is None else (np.asarray(means[0]), np.asarray(means[1]))
    Zc, Uc = np.broadcast_to(t.get("Zc", 0.0), (N,)), np.broadcast_to(t.get("Uc", 0.0), (N,))
    b = -kap * X[:, :N] - eta * Xb[:N] - Y[:, :N] / R
    rhoX = X[:, 1:] - X[:, :N] - b * tau - p["sigma"] * dW - p["delta"] * dNc
    f = -kap * Y[:, :N] - eta * Yb[:N] + p["Q"] * (X[:, :N] - Xb[:N]) + p["Qbar"] * Xb[:N]
    stoch = t["Zd"] * dW + Zc * dW.mean(0) + t["Ud"] * dNc + Uc * dNc.mean(0)
    rhoY = Y[:, 1:] - Y[:, :N] + f * tau - stoch
    rT = Y[:, N] - (p["QT"] * (X[:, N] - Xb[N]) + p["QbarT"] * Xb[N])
    return dict(r0=float(np.mean((X[:, 0] - noise["x0"]) ** 2)), rT=float(np.mean(rT ** 2)),
                CX=np.mean(np.cumsum(rhoX, axis=1) ** 2, axis=0), CY=np.mean(np.cumsum(rhoY, axis=1) ** 2, axis=0),
                rho2=np.mean(rhoY ** 2, axis=0))


def error_moments(p, cand, ref):
    """Per-ensemble node-wise squared errors of the tuple, Z and U through the diagonal-plus-mean Frobenius formula.

    For M = diag(dd) + dc J_p, (1/p)|M|_F^2 = mean(dd^2) + 2 dc mean(dd) / p + dc^2 / p.
    """
    n = cand["X"].shape[0]

    def frob(dd, dc):
        return np.mean(dd ** 2, axis=0) + 2.0 * dc * np.mean(dd, axis=0) / n + dc ** 2 / n

    N = cand["Zd"].shape[1]
    zc = lambda t, k: np.broadcast_to(t.get(k, 0.0), (N,))
    return dict(X=np.mean((cand["X"] - ref["X"]) ** 2, axis=0), Y=np.mean((cand["Y"] - ref["Y"]) ** 2, axis=0),
                Z=frob(cand["Zd"] - ref["Zd"], zc(cand, "Zc") - zc(ref, "Zc")),
                U=p["nu"] * frob(cand["Ud"] - ref["Ud"], zc(cand, "Uc") - zc(ref, "Uc")))


# --- statistics over independent ensembles -------------------------------------------------
# Expectations are means over ensembles; time maxima are taken after that averaging, and
# standard errors come from resampling whole ensembles and recomputing the maxima.

def estimator_value(res):
    """E_{pi,p}: means of the boundary terms plus time maxima of the ensemble-averaged cumulative terms."""
    return float(np.mean([r["r0"] for r in res]) + np.mean([r["rT"] for r in res])
                 + np.mean([r["CX"] for r in res], axis=0).max() + np.mean([r["CY"] for r in res], axis=0).max())


def loss_value(res, tau):
    """The consistency loss of lqinventory.training_loss (terminal term plus 1/tau times the per-step backward residuals)."""
    return float(np.mean([r["rT"] for r in res]) + np.mean([r["rho2"] for r in res], axis=0).sum() / tau)


def tuple_error_components(err, tau):
    return dict(D_X=float(np.mean([e["X"] for e in err], axis=0).max()),
                D_Y=float(np.mean([e["Y"] for e in err], axis=0).max()),
                D_Z=float(tau * np.mean([e["Z"].sum() for e in err])),
                D_U=float(tau * np.mean([e["U"].sum() for e in err])), D_M=0.0)


BOOTSTRAP_SEED = 0


def bootstrap_se(items, stat, n_boot=2000):
    """Standard error of stat(items) from resampling whole ensembles with replacement."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    K = len(items)
    return float(np.std([stat([items[j] for j in rng.integers(0, K, K)]) for _ in range(n_boot)], ddof=1))


def summary_se(res, err, tau, n_boot=2000):
    """Bootstrap standard errors of E, D and L: the resamples of bootstrap_se (whole ensembles, the same index draws
    for all three), with each statistic evaluated on stacked per-ensemble arrays."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    K = len(res)
    idx = np.stack([rng.integers(0, K, K) for _ in range(n_boot)])

    def sample_mean(rows, key):
        """Ensemble mean of rows[.][key] in every bootstrap replicate: indexing by idx gives axes
        (replicate, ensemble[, time]), and the ensemble axis 1 is averaged."""
        return np.array([r[key] for r in rows])[idx].mean(axis=1)

    # Expectations are taken over ensembles first; time maxima and sums then act on (replicate, time) arrays.
    E0 = sample_mean(res, "r0")
    ET = sample_mean(res, "rT")
    EX = sample_mean(res, "CX").max(axis=1)
    EY = sample_mean(res, "CY").max(axis=1)
    E = E0 + ET + EX + EY
    DX = sample_mean(err, "X").max(axis=1)
    DY = sample_mean(err, "Y").max(axis=1)
    # Z and U are summed over time within each ensemble before resampling.
    DZ = tau * np.array([e["Z"].sum() for e in err])[idx].mean(axis=1)
    DU = tau * np.array([e["U"].sum() for e in err])[idx].mean(axis=1)
    D = DX + DY + DZ + DU
    # The loss averages ensembles before summing the per-step residual over time.
    L = ET + sample_mean(res, "rho2").sum(axis=1) / tau
    return tuple(float(np.std(v, ddof=1)) for v in (E, D, L))


def mean_se(v):
    """Mean and standard error over ensembles of a per-ensemble scalar."""
    v = np.asarray(v, float)
    return float(v.mean()), (float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"))


def cost(p, N, tau, X, Y):
    """The mean control cost (mvfbsdej.lqinventory.model.control_cost) of the closed-loop rollout X with controls -Y / R."""
    return float(model.control_cost(p, X, -Y[:, :N] / p["R"], tau).mean())


def regret_bound(C, x, B):
    """The regret bound (sqrt(C x) + sqrt(B))^2 of an estimator or error value x."""
    return float((np.sqrt(C * x) + np.sqrt(B)) ** 2)
