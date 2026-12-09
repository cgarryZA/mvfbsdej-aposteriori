"""Tests for the infinite-activity continuous-mark benchmark mvfbsdej.marks.cutoff and its study module."""
import json

import numpy as np
import pytest
from scipy.integrate import quad

from experiments.marks import cutoff as study
from mvfbsdej.marks import cutoff
from tests.helpers import feature_mark_engine_epi

P = dict(cutoff.DEFAULT)


def _band_gram(lo, hi, lam, order=24):
    """lam * int_lo^hi phi_j phi_k de by Gauss-Legendre quadrature, shape (J, J)."""
    x, w = np.polynomial.legendre.leggauss(order)
    e = lo + 0.5 * (hi - lo) * (x + 1.0)
    F = np.array([cutoff.phi(j, e) for j in range(cutoff.J)])
    return lam * (F * (0.5 * (hi - lo) * w)) @ F.T


class _Draws:
    """A stand-in generator returning prescribed draws: the Poisson counts, the uniforms and the Gaussian
    increments of shape (n, N, J); every other normal draw is zero."""

    def __init__(self, counts=None, uniforms=None, gaussian=None):
        self.counts, self.uniforms, self.gaussian = counts, uniforms, gaussian
        self.poisson_mean = None

    def normal(self, loc=0.0, scale=1.0, size=None):
        return self.gaussian if np.ndim(size) and len(size) == 3 else np.zeros(size)

    def poisson(self, lam, size=None):
        self.poisson_mean = lam
        return self.counts

    def uniform(self, size=None):
        return self.uniforms


def test_tail_gram_matches_quadrature_and_with_the_retained_gram_sums_to_lambda_identity():
    eps, lam = 0.07, 1.7
    tail = cutoff.tail_gram(eps, lam)
    np.testing.assert_allclose(tail, _band_gram(0.0, eps, lam), rtol=0, atol=1e-13)
    np.testing.assert_allclose(cutoff.gram(eps, lam) + tail, lam * np.eye(cutoff.J), rtol=0, atol=1e-14)


def test_retained_gram_is_exact_as_the_band_closes():
    lam = 1.7
    assert not cutoff.gram(1.0, lam).any()
    eta = 1.0 - 1e-8
    G = cutoff.gram(eta, lam)
    v = np.random.default_rng(0).normal(size=(16, cutoff.J))
    np.testing.assert_allclose(np.einsum("nj,jk,nk->n", v, G, v),
                               np.einsum("nj,jk,nk->n", v, _band_gram(eta, 1.0, lam, 8), v),
                               rtol=1e-12, atol=1e-14 * (1.0 - eta) * lam)
    assert np.linalg.eigvalsh(G)[0] >= -1e-14 * (1.0 - eta) * lam


def test_truncation_study_inflation_matches_the_measured_factor_for_a_nearly_closed_band():
    eta = float(np.nextafter(1.0, 0.0))
    row, = study.truncation_study(dict(P), [eta], 8, 0, N=4, amp=0.1)
    assert row["inflation_analytic"] == pytest.approx(row["mismatch"] / row["matched"], rel=1e-9)


def test_compensator_matches_quadrature():
    eta, lam = 0.02, 1.7
    c = cutoff._truncated_compensator(eta, lam)
    for j in range(cutoff.J):
        v = quad(lambda t: lam * cutoff.phi(j, np.exp(t)), np.log(eta), 0.0, epsabs=1e-14, epsrel=1e-12, limit=200)[0]
        assert c[j] == pytest.approx(v, rel=1e-12, abs=1e-13)


def test_completion_factor_accepts_zero_clips_roundoff_and_rejects_negative_covariance():
    assert not cutoff._completion_factor(np.zeros((2, 2))).any()
    B = cutoff._completion_factor(np.diag([1.0, -1e-12]))
    np.testing.assert_allclose(B @ B.T, np.diag([1.0, 0.0]), rtol=0, atol=1e-15)
    for bad in (-np.eye(2), np.diag([-1.0, 0.0, 0.0, 0.0]), np.diag([1.0, -1e-3])):
        with pytest.raises(ValueError, match="not positive semidefinite"):
            cutoff._completion_factor(bad)


def test_drives_given_prescribed_draws():
    p, N, tau = dict(P, Lambda=2.0, eps=0.5), 4, 0.25
    draws = _Draws(counts=np.array([[0, 1, 0, 0]]), uniforms=np.array([0.5]))
    ex = cutoff.simulate_exact(p, N, tau, 1, draws, drive="truncated")
    # Lambda (1/eps - 1) tau = 1/2; a uniform draw of 1/2 gives mark 1 / (2 - 1/2) = 2/3.
    assert draws.poisson_mean == pytest.approx(0.5)
    shift = np.log(2.0) / 2.0
    assert ex["S"][0, 0, 0] == pytest.approx(-shift, abs=1e-15)
    assert ex["S"][0, 1, 0] == pytest.approx(2.0 / 3.0 - shift, abs=1e-15)

    # Eight Gaussian draws: the positive and negative rows of 2I.
    gaussian = np.concatenate([2.0 * np.eye(cutoff.J), -2.0 * np.eye(cutoff.J)]).reshape(2, N, cutoff.J)
    none = np.zeros((2, N), dtype=int)
    bare = cutoff.simulate_exact(p, N, tau, 2, _Draws(counts=none, gaussian=gaussian),
                             drive="truncated")["S"]
    full = cutoff.simulate_exact(p, N, tau, 2, _Draws(counts=none, gaussian=gaussian),
                             drive="completed")["S"]
    extra = (full - bare).reshape(-1, cutoff.J)
    np.testing.assert_allclose(extra.T @ extra / len(extra), tau * cutoff.tail_gram(p["eps"], p["Lambda"]),
                               rtol=0, atol=1e-15)


@pytest.mark.parametrize("drive", ["completed", "truncated"])
def test_exact_tuple_scores_zero_through_the_benchmark_and_the_bundled_estimator(drive):
    p, N, tau = dict(P, eps=0.25), 4, 0.25
    ex = cutoff.simulate_exact(p, N, tau, 8, np.random.default_rng(6), drive=drive)
    Uc = np.broadcast_to(ex["ucoef"][None, :, :], (8, N, cutoff.J))
    assert cutoff.estimators(p, ex, ex["X"], ex["Y"], ex["Z"], Uc, np.zeros((8, N + 1)), N, tau)["Epi"] < 2e-32
    assert feature_mark_engine_epi(p, ex, cutoff.CHI, N, tau) < 2e-32


def test_full_measure_error_over_matched_error_for_each_u_direction():
    p, N, tau = dict(P, eps=0.5), 4, 0.25
    ex = cutoff.simulate_exact(p, N, tau, 8, np.random.default_rng(3), drive="truncated")
    expected = {"Uoff": 2.0, "Uon": 1.25 / (5.0 / 8.0 - np.sqrt(2.0) / np.pi)}
    for mode, ratio in expected.items():
        cand = cutoff.perturb(ex, mode, 0.1, N, tau)
        full = cutoff.true_error(p, ex, *cand, N, tau, measure="full")
        matched = cutoff.true_error(p, ex, *cand, N, tau, measure="matched")
        assert full / matched == pytest.approx(ratio, rel=1e-12), mode


def test_compute_with_reduced_settings(tmp_path, monkeypatch):
    settings = dict(study.PAPER, grids=[4], n_paths=8, modes=["Uon", "Uoff"], eps_amp=[0.1, 0.3],
                    extra_seeds=[1], trunc_paths=6, trunc_sweep=[0.5], trunc_N=4)
    received = []
    real = study.truncation_study
    monkeypatch.setattr(study, "truncation_study", lambda p, sweep, n_paths, *a, **k: received.append(n_paths) or
                        real(p, sweep, n_paths, *a, **k))
    with open(study.compute(settings, tmp_path), encoding="utf-8") as fh:
        doc = json.load(fh)
    N, n = 4, 8
    tau = P["T"] / N
    ex = cutoff.simulate_exact(P, N, tau, n, np.random.default_rng(settings["seed"]))
    assert [(r["mode"], r["eps"]) for r in doc["rows"]] == [("Uon", 0.1), ("Uon", 0.3), ("Uoff", 0.1), ("Uoff", 0.3)]
    assert doc["seed_stability"]["extra_seeds"] == [1] and doc["exactness"][0]["Epi_exact"] < 1e-24
    for row, direction in zip(doc["rows"], (cutoff.CHI, cutoff.CHI, np.eye(cutoff.J)[2], np.eye(cutoff.J)[2])):
        f = row["eps"] * (np.sin(ex["X"][:, :N]) + 0.5)
        C = np.cumsum(f * (ex["S"] @ direction), axis=1)
        assert row["Dpi"] == pytest.approx(tau * P["Lambda"] * (direction @ direction) * float(np.sum(np.mean(f ** 2, axis=0))),
                                           rel=1e-12)
        assert row["Epi"] == pytest.approx((1.0 + P["beta1"] ** 2) * float(np.max(np.mean(C ** 2, axis=0))), rel=1e-12)
    assert received == [doc["trunc_paths"]] == [6] and doc["n_paths"] == 8      # distinct counts reach their calculations
    cut, = doc["truncation_sweep"]
    assert cut["eps"] == 0.5 and cut["mismatch"] / cut["matched"] == pytest.approx(2.0, rel=1e-9)
    assert cut["inflation_analytic"] == pytest.approx(2.0, rel=1e-12)
