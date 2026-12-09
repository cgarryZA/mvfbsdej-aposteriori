"""State-nonlinear fully coupled scalar jump benchmark: b = -tanh(Y), f = g = x + tanh(x)/2, constant sigma = h = 1/2.

The coefficients are a *family* so the same reference machinery runs the analytic linear
check (b = -y, f = g = x), whose exact Euler solution is Y = X, Z = U = 1/2, M = 0.
"""
import numpy as np

from fbsdej_certify import estimator as EST
from fbsdej_certify.estimator import linear_model
from mvfbsdej.linear.model import draw_driving as _linear_draw_driving
from mvfbsdej.methods import split_sample
from mvfbsdej.util import check_unit_horizon

# Engine base keys give beta1 = 0, so sigma = sig0 and h = h0 are constant and only
# b, f, g are replaced below. The jump intensity weight nu(E) is nu1.
DEFAULT = dict(T=1.0, sig0=0.5, h0=0.5, nu1=1.0, x0_mean=0.0, x0_std=1.0,
               family="tanh", a_bar=0.0, beta1=0.0, beta2=1.0, c_bar=0.0, G=1.0, G_bar=0.0)


class Family:
    """Coefficient family: b(y), b'(y), f(x), g(x), g'(x) and the large-|x| asymptote of the decoupling field.

    The asymptote is terminal = (A_N, B_N^+, B_N^-) of g and the backward recursion asymptote_step.
    """

    def __init__(self, name, b, db, f, g, dg, terminal, asymptote_step):
        self.name, self.b, self.db, self.f, self.g, self.dg = name, b, db, f, g, dg
        self.terminal, self.asymptote_step = terminal, asymptote_step


def _tanh_asymptote(A_next, Bp_next, Bm_next, tau):
    # v_i(x) ~ A_{i+1}(x -/+ tau) + B_{i+1}^{+/-} + tau(x +/- 1/2) as x -> +/-inf
    return A_next + tau, Bp_next + tau * (0.5 - A_next), Bm_next - tau * (0.5 - A_next)


def _linear_asymptote(A_next, Bp_next, Bm_next, tau):
    # v_i(x)(1 + tau A_{i+1}) = (A_{i+1} + tau) x + B_{i+1}
    d = 1.0 + tau * A_next
    return (A_next + tau) / d, Bp_next / d, Bm_next / d


FAMILIES = {
    "tanh": Family("tanh",
                   b=lambda y, lib=np: -lib.tanh(y),
                   db=lambda y, lib=np: -(1.0 - lib.tanh(y) ** 2),
                   f=lambda x, lib=np: x + 0.5 * lib.tanh(x),
                   g=lambda x, lib=np: x + 0.5 * lib.tanh(x),
                   dg=lambda x, lib=np: 1.0 + 0.5 * (1.0 - lib.tanh(x) ** 2),
                   terminal=(1.0, 0.5, -0.5),
                   asymptote_step=_tanh_asymptote),
    "linear": Family("linear",
                     b=lambda y, lib=np: -y,
                     db=lambda y, lib=np: -lib.ones_like(y),
                     f=lambda x, lib=np: x,
                     g=lambda x, lib=np: x,
                     dg=lambda x, lib=np: lib.ones_like(x),
                     terminal=(1.0, 0.0, 0.0),
                     asymptote_step=_linear_asymptote),
}


def family(p):
    """The coefficient Family named by p["family"]."""
    return FAMILIES[p["family"]]


def model(p):
    """Engine model: the linear base with beta1 = 0 (constant sigma, h) and the family's b, f, g."""
    fam = family(p)
    base = linear_model(p)
    return base._replace(
        name=f"state_nonlinear_{fam.name}",
        b=lambda X, Y, Z, U, m, N: fam.b(Y[:, :N]),
        f=lambda X, Y, Z, U, m, N: fam.f(X[:, :N]),
        g=lambda XN, mN: fam.g(XN))


def draw_driving(p, N, tau, n, rng):
    """(dW, dNc, x0) of mvfbsdej.linear.model.draw_driving, rounded once to float32 so candidate, reference and scoring share the
    same values."""
    f32 = lambda a: np.asarray(a, dtype=np.float32).astype(np.float64)
    return tuple(f32(a) for a in _linear_draw_driving(p, N, tau, n, rng))


def forward_step(p, X, Y, tau, dW, dNc, lib=np):
    """One Euler step X + tau b(Y) + sig0 dW + h0 dNc of the forward equation; lib is the array library of b."""
    return X + tau * family(p).b(Y, lib) + p["sig0"] * dW + p["h0"] * dNc


def candidate_paths(p, x0, increments, tau, controls, terminal_y, lib=np):
    """split_sample.candidate_paths with forward_step, evaluated with the array library lib, as the Euler step; the
    coefficients have no law dependence, so there is no frozen mean."""
    return split_sample.candidate_paths(
        x0, increments, controls, terminal_y,
        lambda i, X, Y, Z, U, dW_i, dNc_i: forward_step(p, X, Y, tau, dW_i, dNc_i, lib))


def score_E(cand, frozen, md):
    """The estimator channels of a candidate rolled out on the samples md, with the martingale of the candidate zero;
    the coefficients have no law dependence, so frozen holds no statistics."""
    N, tau = md.N, md.tau
    Mh = np.broadcast_to(0.0, (cand.Xh.shape[0], N + 1))
    _, _, rX0, rYT, CX, CY = EST.residuals(model(md.params), cand.Xh, cand.Yh, cand.Zh, cand.Uh, Mh, md.dW, md.dNc,
                                           tau, N, md.x0.ravel(), np.zeros(N + 1))
    return split_sample.channels(rX0, rYT, CX, CY)


def true_D(cand, exact, md):
    """D_pi against the reference tuple exact including its orthogonal martingale; the candidate keeps M = 0."""
    Mh = np.broadcast_to(0.0, (cand.Xh.shape[0], md.N + 1))
    return float(EST.dpi(cand.Xh, cand.Yh, cand.Zh, cand.Uh, Mh, exact["X"], exact["Y"], exact["Z"],
                         exact["U"], md.params["nu1"], md.tau, md.N, refM=exact["M"]))


def training_loss(net, p, N, tau, x0, dW, dNc):
    """FBSNN consistency loss: candidate X driven by the net's Y, residuals of the backward step, terminal mismatch."""
    import torch

    check_unit_horizon(p, N, tau)
    fam = family(p)
    X = x0
    Y, Z, U = net(0.0, X)
    loss = X.new_zeros(())
    weight = 1 / tau
    for i in range(N):
        X_next = forward_step(p, X, Y, tau, dW[:, i:i + 1], dNc[:, i:i + 1], torch)
        Y_next, Z_next, U_next = net((i + 1) / N, X_next)
        residual = (Y_next - Y + tau * fam.f(X, torch) - Z * dW[:, i:i + 1]
                    - U * dNc[:, i:i + 1])
        loss = loss + weight * residual.square().mean()
        X, Y, Z, U = X_next, Y_next, Z_next, U_next
    return loss + (Y - fam.g(X, torch)).square().mean()
