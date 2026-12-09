"""Tabulated Euler reference solver for a scalar fully coupled FBSDE with jumps.

The equation is the Euler scheme on N steps of size tau,

    X_{i+1} = X_i + tau b(Y_i) + sigma Delta W_i + h Delta N~_i,
    Y_i = Y_{i+1} + tau f(X_i) - Z_i Delta W_i - U_i Delta N~_i - Delta M_i,    Y_N = g(X_N),

with constant Brownian and compensated-Poisson coefficients sigma = p["sig0"] and h = p["h0"], jump intensity
lambda = p["nu1"], Delta W_i ~ N(0, tau) and Delta N~_i = K - lambda tau with K ~ Poisson(lambda tau). The
coefficients come from the family passed in: family.b, family.db (b and b'), family.f, family.g and family.dg (g and
g'), and the affine large-|x| asymptote of the decoupling field, family.terminal = (A_N, B_N^+, B_N^-) of g and
family.asymptote_step(A_{i+1}, B_{i+1}^+, B_{i+1}^-, tau) = (A_i, B_i^+, B_i^-).

The discrete solution is Markov, Y_i = v_i(X_i), with v_N = g and, for
H_i(s) := E[v_{i+1}(s + sigma sqrt(tau) xi + h (K - lambda tau))],

    v_i(x) = H_i(x + tau b(v_i(x))) + tau f(x).

Each v_i is tabulated on a uniform grid of [-L, L] with a monotone interpolant and affine tails
v_i(x) = A_i x + B_i^{+/-} beyond +/-L, the integrands z_i, u_i are the one-step Kunita--Watanabe
projections computed by direct quadrature (with the identities z = sigma H', u = H(s + h) - H(s) as
cross-checks), and the orthogonal martingale is reconstructed along simulated reference paths.

The root bracket of the implicit step assumes b nonincreasing (b' <= 0) and v_{i+1} nondecreasing,
so that y - H_i(x + tau b(y)) has derivative at least 1; every tabulated v_i is checked to be
increasing before the next step uses it.
"""
from dataclasses import dataclass
import math
import time

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.special import gammaln, roots_hermitenorm
from scipy.stats import poisson

from fbsdej_certify.estimator import dpi as _dpi
from mvfbsdej.util import CHANNEL_SUM_RTOL, error_components


@dataclass(frozen=True)
class ReferenceConfig:
    """Resolution controls of one reference level: the requested grid spacing dx on [-L, L], the Gauss--Hermite
    order Q, the weighted Poisson tail tolerance and the root tolerance of the implicit step."""
    dx: float
    L: float
    Q: int
    tail_tol: float
    root_tol: float


def gauss_hermite(Q):
    """Probabilists' Gauss--Hermite nodes and weights normalised against the standard normal density."""
    xi, w = roots_hermitenorm(Q)
    return xi, w / math.sqrt(2.0 * math.pi)


def poisson_terms(lam_tau, tail_tol, cap=120):
    """Poisson(lam_tau) weights up to the smallest K_max <= cap whose weighted tail E[(1+K)^2 1_{K>K_max}] is below tail_tol.

    The tail is the full infinite one, from the factorial moments: with S(j) = P(K > j),
    E[(1+K)^2 1_{K>k}] = S(k) + 3 mu S(k-1) + mu^2 S(k-2). Returns the array of counts 0, ..., K_max, their Poisson
    probabilities, the weighted tail at K_max and the omitted probability S(K_max).
    """
    k = np.arange(cap + 1)
    tail = (poisson.sf(k, lam_tau) + 3.0 * lam_tau * poisson.sf(k - 1, lam_tau)
            + lam_tau ** 2 * poisson.sf(k - 2, lam_tau))
    ok = np.nonzero(tail < tail_tol)[0]
    if len(ok) == 0:
        raise ValueError(f"Poisson weighted tail {tail[-1]:.3e} at the cap {cap} is not below {tail_tol:g}")
    K = int(ok[0])
    kk = k[:K + 1]
    w = np.exp(-lam_tau + kk * np.log(lam_tau) - gammaln(kk + 1))
    return kk, w, float(tail[K]), float(poisson.sf(K, lam_tau))


class Quadrature:
    """Product rule for E[phi(s + sigma sqrt(tau) xi + h (K - lambda tau))] on arrays of s."""

    def __init__(self, p, tau, cfg):
        if not p["nu1"] > 0.0:
            raise ValueError(f"Quadrature: the U projection divides by the jump intensity nu1, which must be positive, "
                             f"got {p['nu1']!r}")
        self.xi, wxi = gauss_hermite(cfg.Q)
        self.k, wk, self.poisson_tail, self.poisson_omitted = poisson_terms(p["nu1"] * tau, cfg.tail_tol)
        self.W = wk[:, None] * wxi[None, :]
        self.sig_rt, self.h, self.lam_tau, self.tau = p["sig0"] * math.sqrt(tau), p["h0"], p["nu1"] * tau, tau
        self.jump = self.h * (self.k - self.lam_tau)

    def points(self, s):
        return s[:, None, None] + self.sig_rt * self.xi[None, None, :] + self.jump[None, :, None]

    def expect(self, field, s, block=2048):
        """sum_{k,j} W_kj phi(point) for the callable phi = field, in node blocks."""
        out = np.empty(len(s))
        for a in range(0, len(s), block):
            V = field(self.points(s[a:a + block]))
            out[a:a + block] = (V * self.W[None]).sum(axis=(1, 2))
        return out

    def H_Z_U(self, field, s, block=2048):
        """H = E[v(X')], Z = (1/tau) E[v(X') Delta W] and U = (1/(lambda tau)) E[v(X') Delta N~], with
        Delta W = sqrt(tau) xi and Delta N~ = K - lambda tau, from one evaluation of the field per node block."""
        H, Z, U = np.empty(len(s)), np.empty(len(s)), np.empty(len(s))
        Wz, Wu = self.W * self.xi[None, :], self.W * (self.k - self.lam_tau)[:, None]
        for a in range(0, len(s), block):
            V = field(self.points(s[a:a + block]))
            H[a:a + block] = (V * self.W[None]).sum(axis=(1, 2))
            Z[a:a + block] = (V * Wz[None]).sum(axis=(1, 2))
            U[a:a + block] = (V * Wu[None]).sum(axis=(1, 2))
        return H, Z / math.sqrt(self.tau), U / self.lam_tau


class Field:
    """Grid function with a monotone (PCHIP) or cubic-spline interpolant inside [-L, L] and affine tails of slope A."""

    def __init__(self, x, v, slope, monotone=True):
        self.x, self.v, self.slope = np.asarray(x, float), np.asarray(v, float), float(slope)
        self.L = float(self.x[-1])
        self.interp = PchipInterpolator(self.x, self.v) if monotone else CubicSpline(self.x, self.v)
        self.dinterp = self.interp.derivative()
        self.vL, self.vR = float(self.v[0]), float(self.v[-1])

    def __call__(self, q):
        q = np.asarray(q, float)
        out = self.interp(np.clip(q, -self.L, self.L))
        return np.where(q > self.L, self.vR + self.slope * (q - self.L),
                        np.where(q < -self.L, self.vL + self.slope * (q + self.L), out))

    def deriv(self, q):
        q = np.asarray(q, float)
        inside = self.dinterp(np.clip(q, -self.L, self.L))
        return np.where(np.abs(q) > self.L, self.slope, inside)


class ExactField:
    """The terminal field as the exact function g and its derivative."""

    def __init__(self, fun, dfun):
        self.fun, self.dfun = fun, dfun

    def __call__(self, q):
        return self.fun(np.asarray(q, float))

    def deriv(self, q):
        return self.dfun(np.asarray(q, float))


def solve_implicit(x, field_next, quad, fam, tau, root_tol, max_iter=60):
    """v_i on the grid: the unique root of F(y) = y - H(x + tau b(y)) - tau f(x), by bracketed Newton.

    F' = 1 - tau b'(y) H'(.) >= 1, so |y* - y0| <= |F(y0)| gives a bracket around the
    explicit guess y0 = H(x) + tau f(x); Newton steps leaving the bracket are replaced by
    bisection. Returns the root array, iteration count and maximum absolute residual at exit.
    """
    fx = fam.f(x)
    y = quad.expect(field_next, x) + tau * fx

    def F_and_dF(yv, idx):
        s = x[idx] + tau * fam.b(yv)
        return yv - quad.expect(field_next, s) - tau * fx[idx], 1.0 - tau * fam.db(yv) * quad.expect(field_next.deriv, s)

    idx = np.arange(len(x))
    F, dF = F_and_dF(y, idx)
    lo, hi = y - np.abs(F), y + np.abs(F)
    active = np.abs(F) >= root_tol
    its = 0
    while active.any() and its < max_iter:
        its += 1
        a = np.nonzero(active)[0]
        ya, Fa, dFa = y[a], F[a], dF[a]
        hi[a] = np.where(Fa > 0, ya, hi[a])
        lo[a] = np.where(Fa > 0, lo[a], ya)
        step = ya - Fa / dFa
        inside = (step >= lo[a]) & (step <= hi[a])      # closed: in affine tails F' = 1 + O(1e-14) puts the step on the edge
        y[a] = np.where(inside, step, 0.5 * (lo[a] + hi[a]))
        F[a], dF[a] = F_and_dF(y[a], a)
        active[a] = (np.abs(F[a]) >= root_tol) & (hi[a] - lo[a] > root_tol)
    return y, its, float(np.max(np.abs(F)))


class Reference:
    """Tables v_i (i <= N) and z_i, u_i (i < N) with their interpolants, the asymptotes and build diagnostics, and the
    coefficient family they were built for, which gives the terminal field and the coefficients of simulate."""

    def __init__(self, p, N, tau, cfg, x, v, z, u, A, Bp, Bm, diagnostics, *, family):
        self.p, self.N, self.tau, self.cfg, self.x = dict(p), int(N), float(tau), cfg, np.asarray(x, float)
        self.v, self.z, self.u = np.asarray(v, float), np.asarray(z, float), np.asarray(u, float)
        self.A, self.Bp, self.Bm, self.diagnostics = np.asarray(A, float), np.asarray(Bp, float), np.asarray(Bm, float), diagnostics
        self.family = family
        # v_N is the exact g whether the reference is freshly built or reloaded; v[N] is kept tabulated for the record only.
        self.fields = [Field(x, v[i], A[i]) for i in range(N)] + [ExactField(family.g, family.dg)]
        self.zfields = [Field(x, z[i], 0.0, monotone=False) for i in range(N)]
        self.ufields = [Field(x, u[i], 0.0, monotone=False) for i in range(N)]

    def simulate(self, dW, dNc, x0):
        """Reference tuple on the given driving arrays: X along its own state path, Y = v_i(X), Z, U from the tables, M
        reconstructed. The initial states x0 are one-dimensional, one per path, and dW and dNc have shape (paths, N);
        any other shape raises ValueError before a path is propagated."""
        x0 = np.asarray(x0, float)
        if x0.ndim != 1:
            raise ValueError(f"Reference.simulate: x0 has shape {x0.shape}, expected one initial state per path")
        n, N, tau = x0.shape[0], self.N, self.tau
        for name, a in (("dW", dW), ("dNc", dNc)):
            if np.shape(a) != (n, N):
                raise ValueError(f"Reference.simulate: {name} has shape {np.shape(a)}, expected {(n, N)} "
                                 f"(one row per initial state, one column per step of this reference)")
        X, Y = np.empty((n, N + 1)), np.empty((n, N + 1))
        Z, U = np.empty((n, N)), np.empty((n, N))
        X[:, 0] = x0
        for i in range(N):
            Y[:, i] = self.fields[i](X[:, i])
            Z[:, i], U[:, i] = self.zfields[i](X[:, i]), self.ufields[i](X[:, i])
            X[:, i + 1] = X[:, i] + tau * self.family.b(Y[:, i]) + self.p["sig0"] * dW[:, i] + self.p["h0"] * dNc[:, i]
        Y[:, N] = self.fields[N](X[:, N])
        dM = Y[:, 1:] - Y[:, :N] + tau * self.family.f(X[:, :N]) - Z * dW - U * dNc
        M = np.concatenate([np.zeros((n, 1)), np.cumsum(dM, axis=1)], axis=1)
        return dict(X=X, Y=Y, Z=Z, U=U, M=M, dW=dW, dNc=dNc)


def build_reference(p, N, tau, cfg, *, family):
    """Backward recursion on the grid of cfg for the coefficient family, with sigma, h and lambda from p, returning a
    Reference with per-step diagnostics."""
    quad = Quadrature(p, tau, cfg)
    M = int(round(2 * cfg.L / cfg.dx))
    x = np.linspace(-cfg.L, cfg.L, M + 1)
    spacing = 2 * cfg.L / M                            # realised spacing; equals cfg.dx when it divides [-L, L]
    A, Bp, Bm = np.empty(N + 1), np.empty(N + 1), np.empty(N + 1)
    A[N], Bp[N], Bm[N] = family.terminal
    v = np.empty((N + 1, M + 1))
    z = np.empty((N, M + 1))
    u = np.empty((N, M + 1))
    v[N] = family.g(x)
    steps = []
    t0 = time.perf_counter()
    for i in range(N - 1, -1, -1):
        A[i], Bp[i], Bm[i] = family.asymptote_step(A[i + 1], Bp[i + 1], Bm[i + 1], tau)
        nxt = Field(x, v[i + 1], A[i + 1]) if i + 1 < N else ExactField(family.g, family.dg)
        v[i], its, resid = solve_implicit(x, nxt, quad, family, tau, cfg.root_tol)
        if not np.all(np.isfinite(v[i])) or np.min(np.diff(v[i])) <= 0.0 or resid > cfg.root_tol:
            raise RuntimeError(
                f"reference step {i}: field not finite, not increasing (min increment "
                f"{np.min(np.diff(v[i])):.3e}) or root residual {resid:.3e} above {cfg.root_tol:g}")
        s = x + tau * family.b(v[i])
        H_s, z[i], u[i] = quad.H_Z_U(nxt, s)
        z_id, u_id = p["sig0"] * quad.expect(nxt.deriv, s), quad.expect(nxt, s + p["h0"]) - H_s
        dv = np.diff(v[i])
        steps.append(dict(
            i=i, newton_iterations=its, max_abs_F=resid,
            min_grid_increment=float(dv.min()), lipschitz_estimate=float(dv.max() / spacing),
            z_identity_dev=float(np.max(np.abs(z[i] - z_id))), u_identity_dev=float(np.max(np.abs(u[i] - u_id))),
            tail_dev_right=float(abs(v[i][-1] - (A[i] * cfg.L + Bp[i]))),
            tail_dev_left=float(abs(v[i][0] - (-A[i] * cfg.L + Bm[i])))))
    worst = lambda key: max(step[key] for step in steps)
    diagnostics = dict(
        grid_points=M + 1, poisson_K_max=int(quad.k[-1]),
        poisson_weighted_tail=quad.poisson_tail, poisson_omitted_probability=quad.poisson_omitted,
        build_seconds=time.perf_counter() - t0,
        max_newton_iterations=worst("newton_iterations"), max_abs_F=worst("max_abs_F"),
        min_grid_increment=min(step["min_grid_increment"] for step in steps),
        max_lipschitz_estimate=worst("lipschitz_estimate"),
        max_z_identity_dev=worst("z_identity_dev"), max_u_identity_dev=worst("u_identity_dev"),
        max_tail_dev=max(worst("tail_dev_right"), worst("tail_dev_left")), steps=steps)
    return Reference(p, N, tau, cfg, x, v, z, u, A, Bp, Bm, diagnostics, family=family)


def coupled_dpi(a, b, N, tau, nu):
    """D_pi between two reference tuples a, b simulated on common driving arrays (Reference.simulate), with every
    component including the martingale; nu is the jump intensity."""
    comp = error_components(a["X"], a["Y"], a["Z"], a["U"], a["M"][:, N], b, nu, tau)
    total = float(_dpi(a["X"], a["Y"], a["Z"], a["U"], a["M"], b["X"], b["Y"], b["Z"], b["U"], nu, tau, N, refM=b["M"]))
    # The components and the estimator's total are independent float64 reductions; the 1e-300 floor keeps the bound
    # positive when the total is 0.
    if abs(total - sum(comp.values())) > CHANNEL_SUM_RTOL * max(total, 1e-300):
        raise RuntimeError(f"coupled_dpi: the estimator's D_pi {total!r} is not the sum {sum(comp.values())!r} of "
                           f"its components {comp}")
    return dict(D_pi=total, **comp, E_M_N_sq_a=float(np.mean(a["M"][:, N] ** 2)))
