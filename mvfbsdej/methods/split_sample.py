"""Calculation of a candidate's saved estimator channels and D_pi on supplied NumPy driving samples, with the numerical
types it works on: ModelData, Candidate, FrozenStats and Evaluation. Scoring uses NumPy arrays. Torch network
evaluation lives in mvfbsdej.methods.neural."""
from types import MappingProxyType
from typing import Callable, NamedTuple, Optional

import numpy as np

from fbsdej_certify import estimator as EST


class ModelData:
    """Driving noise dW, dNc of shape (paths, N), initial condition x0 of shape (paths,), the grid N, tau and the
    model params of the samples a candidate is evaluated on."""
    __slots__ = ("dW", "dNc", "x0", "N", "tau", "params")
    def __init__(self, dW, dNc, x0, N, tau, params):
        self.dW, self.dNc, self.x0, self.N, self.tau, self.params = dW, dNc, x0, N, tau, params

    @classmethod
    def in_float32(cls, dW, dNc, x0, N, tau, params):
        """ModelData whose dW, dNc and x0 are float32 copies of the arrays supplied: the samples as a candidate that
        works in float32 sees them."""
        return cls(dW=np.array(dW, dtype=np.float32), dNc=np.array(dNc, dtype=np.float32),
                   x0=np.array(x0, dtype=np.float32), N=N, tau=tau, params=params)


class Candidate:
    """A candidate tuple along a batch of paths: Xh and Yh of shape (paths, N + 1), Zh and Uh of shape (paths, N).
    Its orthogonal martingale is zero."""
    __slots__ = ("Xh", "Yh", "Zh", "Uh")
    def __init__(self, Xh, Yh, Zh, Uh):
        self.Xh, self.Yh, self.Zh, self.Uh = Xh, Yh, Zh, Uh


def candidate_paths(x0, increments, controls, terminal_y, step):
    """The lists Xs, Ys, Zs, Us of a candidate rolled out along a model's Euler recursion, which each model's
    candidate_paths supplies with its forward step: X_0 = x0, (Y_i, Z_i, U_i) = controls(i, X_i) and
    X_{i+1} = step(i, X_i, Y_i, Z_i, U_i, dW_i, dNc_i); Y_N = terminal_y(X_N).

    increments yields the pair (dW_i, dNc_i) of each of the N steps. Xs and Ys have N + 1 entries, Zs and Us N. The
    arrays may be NumPy or Torch; nothing here depends on the library."""
    X = x0
    Xs, Ys, Zs, Us = [X], [], [], []
    for i, (dW_i, dNc_i) in enumerate(increments):
        Yi, Zi, Ui = controls(i, X)
        Ys.append(Yi)
        Zs.append(Zi)
        Us.append(Ui)
        X = step(i, X, Yi, Zi, Ui, dW_i, dNc_i)
        Xs.append(X)
    Ys.append(terminal_y(X))
    return Xs, Ys, Zs, Us


class FrozenStats:
    """Immutable per-benchmark statistic payload frozen from a pilot; ``stats`` is a read-only mapping from a name
    to a read-only array."""
    __slots__ = ("_stats",)
    def __init__(self, stats):
        frozen = {}
        for k, v in dict(stats).items():
            a = np.array(v, copy=True)
            a.flags.writeable = False
            frozen[k] = a
        self._stats = MappingProxyType(frozen)

    @property
    def stats(self):
        return self._stats


def channels(rX0, rYT, CX, CY):
    """The saved estimator channels of a candidate's residual bridges, in the order of the returned dict: the four
    contributions E_X0, E_YT, E_CX and E_CY of E_pi (``EST.epi_from_bridges``); i_star, the time index at which the mean
    squared backward bridge E|C^Y_i|^2 is largest, a diagnostic that is not part of the sum; and E_pi, the sum of the
    four contributions."""
    out = EST.epi_from_bridges(CX, CY, rX0, rYT)
    return dict(E_X0=out["rX0"], E_YT=out["rYT"], E_CX=out["CXmax"], E_CY=out["CYmax"],
                i_star=int(np.mean(CY ** 2, 0).argmax()), E_pi=out["Epi"])


def no_pilot_stats():
    """The empty frozen statistics of a model whose coefficients have no law dependence (pilot_stats = None)."""
    return FrozenStats(stats={})


class Evaluation(NamedTuple):
    """The operations that score one family of candidates on supplied samples. producer is whatever defines a
    candidate: a Torch net, evaluated on the device it was loaded on, polynomial fields, ...

    pilot_stats(producer, md) -> FrozenStats: the statistics the candidate's coefficients depend on, frozen from the
        pilot samples md; None for a model without law dependence.
    rollout(producer, md, frozen) -> Candidate: the candidate along the samples md, driven by frozen.
    score_E(cand, frozen, md) -> dict: the saved estimator channels, as ``channels`` returns them.
    true_D(cand, exact, md) -> float: D_pi against the exact reference on the same driving inputs.
    true_D_parts(cand, exact, md) -> (D_pi, {component: value}), optional, with D_pi as true_D returns it."""
    pilot_stats: Optional[Callable]
    rollout: Callable
    score_E: Callable
    true_D: Callable
    true_D_parts: Optional[Callable] = None


class ScoredCandidate:
    """The result of score_candidate: the rolled-out candidate, its channels (the dict score_E returns, including
    E_pi), D_pi, the components of D_pi (empty without true_D_parts) and the largest absolute and relative
    discrepancy between the frozen pilot statistics and the candidate's."""
    __slots__ = ("candidate", "channels", "D_pi", "parts", "sup_abs", "sup_rel")
    def __init__(self, candidate, channels, D_pi, parts, sup_abs, sup_rel):
        self.candidate, self.channels, self.D_pi, self.parts = candidate, channels, D_pi, parts
        self.sup_abs, self.sup_rel = sup_abs, sup_rel


def score_candidate(evaluation, producer, md_pilot, md_score, exact):
    """The scores of one candidate on supplied driving samples.

    evaluation is an Evaluation; producer defines the candidate; md_pilot is the pilot ModelData, or None for a model
    without law dependence, and md_score the scoring ModelData, drawn independently of the pilot, whose float64 exact
    reference is exact. The statistics frozen from the pilot samples, the candidate rolled out on md_score and its
    channels, D_pi and, when the evaluation has true_D_parts, the components of D_pi are computed once. Returns a
    ScoredCandidate."""
    # An object with these operations as attributes serves as an Evaluation; it may leave the two optional ones out.
    pilot_stats = getattr(evaluation, "pilot_stats", None)
    if md_pilot is not None and pilot_stats is None:
        raise ValueError("score_candidate: pilot samples were given, but the evaluation has no pilot_stats")
    frozen = no_pilot_stats() if md_pilot is None else pilot_stats(producer, md_pilot)
    cand = evaluation.rollout(producer, md_score, frozen)
    ch = evaluation.score_E(cand, frozen, md_score)
    if getattr(evaluation, "true_D_parts", None) is not None:
        D, parts = evaluation.true_D_parts(cand, exact, md_score)
    else:
        D, parts = evaluation.true_D(cand, exact, md_score), {}
    sup_abs, sup_rel = pilot_discrepancy(frozen, cand)
    return ScoredCandidate(cand, ch, D, parts, sup_abs, sup_rel)


def pilot_discrepancy(frozen, cand):
    """(sup_abs, sup_rel): the largest absolute and relative difference between each statistic frozen from the pilot
    and the same statistic averaged over the candidate's paths. Only the statistics the pilot froze are reduced from
    the candidate."""
    cand_paths = {"mX": cand.Xh, "mY": cand.Yh}
    sup_abs, sup_rel = 0.0, 0.0
    for k in frozen.stats:
        a = np.asarray(frozen.stats[k], float)
        if k not in cand_paths:
            raise KeyError(f"No candidate statistic matches {k!r}.")
        b = np.mean(cand_paths[k], axis=0, dtype=np.float64)
        if a.shape != b.shape:
            raise ValueError(
                f"Statistic {k!r}: pilot shape {a.shape} differs from candidate shape "
                f"{b.shape}.")
        diff = float(np.max(np.abs(a - b)))
        if not np.isfinite(diff):
            raise ValueError(f"Non-finite candidate/pilot discrepancy for statistic {k!r}.")
        sup_abs = max(sup_abs, diff)
        sup_rel = max(sup_rel, diff / max(float(np.max(np.abs(a))), 1e-300))
    return sup_abs, sup_rel
