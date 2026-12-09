"""Tests for the continuous-mark benchmark mvfbsdej.marks.continuous and its study module."""
import json
from collections import Counter

import numpy as np
import pytest

from experiments.marks import continuous as study
from mvfbsdej.marks import continuous
from tests.helpers import feature_mark_engine_epi


class _Marks:
    """A stand-in generator returning prescribed Poisson counts and mark locations (in path-major order); every
    normal draw is zero."""

    def __init__(self, counts, marks):
        self.counts, self.marks, self.poisson_mean = np.asarray(counts), np.asarray(marks, dtype=float), None

    def poisson(self, mean, size):
        self.poisson_mean = mean
        assert size == self.counts.shape
        return self.counts

    def uniform(self, size):
        assert size == len(self.marks)
        return self.marks

    def normal(self, loc=0.0, scale=1.0, size=None):
        return np.zeros(size)


def test_exact_tuple_scores_zero_through_the_benchmark_and_the_bundled_estimator():
    p, N, tau = dict(continuous.DEFAULT), 4, 0.25
    ex = continuous.simulate_exact(p, N, tau, 8, np.random.default_rng(6))
    Uc = np.broadcast_to(ex["ucoef"][None, :, :], (8, N, continuous.J))
    assert continuous.estimators(p, ex, ex["X"], ex["Y"], ex["Z"], Uc, np.zeros((8, N + 1)), N, tau)["Epi"] < 1e-30
    assert feature_mark_engine_epi(p, ex, continuous.CHI, N, tau) < 1e-30


def test_marks_are_binned_into_their_cell_and_compensated_on_the_constant_feature_only():
    """At Lambda = 2, tau = 1/4 the Poisson mean is 1/2. An empty cell has sums [-1/2, 0, 0, 0]; marks at 1/4 and 1/2
    give phi_0 = 2 - 1/2, phi_1 = sqrt2 (cos pi/4 + cos pi/2) = 1, phi_2 = sqrt2 (cos pi/2 + cos pi) = -sqrt2 and
    phi_3 = sqrt2 (cos 3pi/4 + cos 3pi/2) = -1."""
    gen = _Marks([[0, 2]], [0.25, 0.5])
    S = continuous._draw_marks(gen, 2.0, 0.25, 1, 2)
    assert gen.poisson_mean == pytest.approx(0.5)
    np.testing.assert_allclose(S[0, 0], [-0.5, 0, 0, 0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(S[0, 1], [1.5, 1.0, -np.sqrt(2.0), -1.0], rtol=0, atol=1e-15)


def test_on_and_off_profile_errors_and_estimators_for_prescribed_marks():
    """Two paths, two steps, T = 1/2, Lambda = 2, beta1 = 1/2, zero initial state and exogenous coefficients, so that
    X = 0 and dU = (1/2) direction in every cell. Counts [[0, 1], [2, 0]] with marks [1/2, 1/4, 1/2] give the feature
    sums S_i below. D_pi = tau Lambda sum_i |dU|^2 = (1/2)(2)(1/4)|direction|^2 with |chi|^2 = 5/4 and |e_2|^2 = 1.
    The forward and backward residual increments are beta1 F_i and -F_i with F_i = (1/2) direction . S_i, so
    E_pi = (1 + beta1^2) max_k mean_paths C_k^2 with C_k = sum_{i<=k} F_i."""
    p = dict(continuous.DEFAULT, T=0.5, Lambda=2.0, beta1=0.5, sig0=0.0, h0=0.0, x0_mean=0.0, x0_std=0.0)
    N, tau = 2, 0.25
    s2 = np.sqrt(2.0)
    S = np.array([[[-0.5, 0, 0, 0], [0.5, 0, -s2, 0]],
                  [[1.5, 1.0, -s2, -1.0], [-0.5, 0, 0, 0]]])
    ex = continuous.simulate_exact(p, N, tau, 2, _Marks([[0, 1], [2, 0]], [0.5, 0.25, 0.5]))
    np.testing.assert_allclose(ex["S"], S, rtol=0, atol=1e-15)
    assert not ex["X"].any()
    # On-profile: F = [[-1/4, 1/4], [1, -1/4]], C = [[-1/4, 0], [1, 3/4]]: the residual peaks after step one,
    # (1/16 + 1) / 2 = 17/32. Off-profile: F = [[0, -sqrt2/2], [-sqrt2/2, 0]], C = [[0, -sqrt2/2], [-sqrt2/2,
    # -sqrt2/2]]: the residual peaks after step two, (1/2 + 1/2) / 2 = 1/2.
    for mode, D, E in (("Uon", 5 / 16, 85 / 128), ("Uoff", 1 / 4, 5 / 8)):
        cand = continuous.perturb(ex, mode, 1.0, N, tau)
        assert continuous.true_error(p, ex, *cand, N, tau) == pytest.approx(D, rel=1e-12)
        assert continuous.estimators(p, ex, *cand, N, tau)["Epi"] == pytest.approx(E, rel=1e-12)


def test_compute_writes_each_grid_mode_and_amplitude_cell_once(tmp_path):
    settings = dict(study.PAPER, grids=[2, 4], modes=["X", "Uoff"], eps=[0.1, 0.3], n_paths=8)
    doc = study.compute(settings, tmp_path)
    with open(doc, encoding="utf-8") as fh:
        doc = json.load(fh)
    assert Counter((r["N"], r["mode"], r["eps"]) for r in doc["rows"]) == Counter(
        (N, mode, eps) for N in (2, 4) for mode in ("X", "Uoff") for eps in (0.1, 0.3))
    assert [e["N"] for e in doc["exactness"]] == [2, 4]
    assert all(e["Epi_exact"] < 1e-30 for e in doc["exactness"])
    rows = {(r["N"], r["mode"], r["eps"]): r for r in doc["rows"]}
    for r in doc["rows"]:
        assert r["Epi"] == pytest.approx(r["E_X0"] + r["E_YT"] + r["E_CX"] + r["E_CY"], rel=1e-14)
    # Both perturbations are linear in eps on common draws, so both squared scores grow by (0.3 / 0.1)^2 = 9.
    for N in (2, 4):
        for mode in ("X", "Uoff"):
            small, large = rows[N, mode, 0.1], rows[N, mode, 0.3]
            assert small["Epi"] > 0 and small["Dpi"] > 0
            assert large["Epi"] == pytest.approx(9 * small["Epi"], rel=1e-10)
            assert large["Dpi"] == pytest.approx(9 * small["Dpi"], rel=1e-10)


def test_effectivity_is_the_ratio_of_the_two_squared_scores():
    assert study.effectivity(dict(N=8, mode="Uoff", eps=0.1, Dpi=0.4, Epi=0.5)) == pytest.approx(0.8)


@pytest.mark.parametrize("Epi, Dpi, match", [(-1.0, -0.4, "Epi=-1.0, Dpi=-0.4 not finite"),
                                             (0.0, 0.4, r"Epi = 0 \(Dpi = 0\.4\), where the effectivity D/E is undefined")])
def test_effectivity_rejects_negative_squared_scores_and_a_zero_denominator(Epi, Dpi, match):
    row = dict(N=16, mode="Uoff", eps=0.1, Dpi=Dpi, Epi=Epi)
    with pytest.raises(ValueError, match=rf"cell \(N=16, mode=Uoff, eps=0.1\): {match}"):
        study.effectivity(row)
