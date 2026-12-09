"""Sine-terminal benchmark: a worked exact tuple and a worked M-only perturbation through the study."""
import json

import numpy as np
import pytest

from experiments import sine as study
from mvfbsdej import sine


class _Draws:
    """A generator that returns prescribed draws in the order simulate_exact asks for them: the Brownian
    increments, the Poisson counts, then the standard initial draws."""

    def __init__(self, dW, counts, x0):
        self.normals = [np.array(dW, dtype=float), np.array(x0, dtype=float)]
        self.counts = np.array(counts)

    def normal(self, loc=0.0, scale=1.0, size=None):
        out = self.normals.pop(0)
        assert out.shape == (size if isinstance(size, tuple) else (size,))
        return out

    def poisson(self, lam, size=None):
        assert self.counts.shape == size
        return self.counts


@pytest.fixture
def prescribed(monkeypatch):
    """The study setup on grid 2, two paths and one seed with the default coefficients: initial draws (-1, 1),
    Brownian increments (1, 0) and (1, 1/2), jump counts (0, 1) and (1, 0)."""
    real = sine.simulate_exact

    def simulate(p, N, tau, n, rng):
        return real(p, N, tau, n, _Draws([[1.0, 0.0], [1.0, 0.5]], [[0, 1], [1, 0]], [-1.0, 1.0]))

    monkeypatch.setattr(sine, "simulate_exact", simulate)
    return dict(study.PAPER, grids=[2], modes=["M"], eps=[0.5], n_paths=2, n_seeds=1)


def test_the_exact_two_step_tuple_on_a_prescribed_path():
    """T=2, step 1, a=k=sig0=1, eps=1/4, beta2=nu1=1/2, h0=pi, one path from 0 with increments (pi/2, 0) and no
    jumps visits (0, 0, -pi/2); with q=exp(-3/2) the coefficients and martingale increment are closed form."""
    p = dict(sine.DEFAULT, T=2.0, a=1.0, eps=0.25, k=1.0, beta2=0.5, sig0=1.0, h0=np.pi, nu1=0.5,
             x0_mean=0.0)
    e = sine.simulate_exact(p, 2, 1.0, 1, _Draws([[np.pi / 2, 0.0]], [[0, 0]], [0.0]))
    q = np.exp(-1.5)
    assert e["X"][0] == pytest.approx([0.0, 0.0, -np.pi / 2], abs=1e-15)
    assert e["Z"][0, 0] == pytest.approx(1.5 - q ** 2 / 4, abs=1e-14)
    assert e["U"][0, 1] == pytest.approx(np.pi + q / 2, abs=1e-14)
    assert e["M"][0, 2] - e["M"][0, 1] == pytest.approx(-0.25 + q / 2, abs=1e-14)
    assert e["Y"][0, 2] == pytest.approx(-np.pi / 2 - 0.25, abs=1e-14)
    Epi, Rpi = sine.estimators(p, e, e["X"], e["Y"], e["Z"], e["U"], e["M"], 2, 1.0)
    assert Epi < 1e-24 and Rpi < 1e-22


def test_an_M_only_perturbation_through_the_study(prescribed, tmp_path):
    """At amplitude 1/2 the added martingale is 1/4 on both paths after step one and ends at 0 and 1/8, so its
    maximum mean square (the estimator) is 1/16 and its terminal mean square (the squared true error) is 1/128."""
    with open(study.compute(prescribed, tmp_path), encoding="utf-8") as fh:
        (row,) = json.load(fh)["rows"]
    assert (row["N"], row["seed"], row["mode"], row["eps"]) == (2, 0, "M", 0.5)
    assert row["Epi"] == pytest.approx(1 / 16, abs=1e-14)
    assert row["Dpi"] == pytest.approx(1 / 128, abs=1e-14)


def test_signed_eps_margin_and_gate():
    p = dict(sine.DEFAULT, a=0.5, eps=-0.3, k=2.0)
    assert sine.alpha_terminal(p) < 0
    with pytest.raises(ValueError, match="monotonicity margin"):
        sine.simulate_exact(p, 4, p["T"] / 4, 10, np.random.default_rng(0))


def test_mesh_consistency_guard():
    p = dict(sine.DEFAULT)
    with pytest.raises(ValueError, match="N\\*tau"):
        sine.simulate_exact(p, 8, 0.05, 10, np.random.default_rng(0))


def test_summary_refuses_a_row_without_a_defined_effectivity():
    row = dict(N=8, seed=0, mode="X", eps=0.1, Epi=0.0, Dpi=0.0)
    good = dict(row, Epi=1.0, Dpi=1.0)
    with pytest.raises(ValueError, match=r"cell \(N=8, seed=0, mode=X, eps=0.1\): Epi = 0"):
        study.summarise([good, row], sine.DEFAULT)


@pytest.mark.parametrize("empty", ["grids", "modes", "eps"])
def test_an_empty_sweep_is_refused_and_keeps_the_previous_result(prescribed, tmp_path, empty):
    path = study.compute(prescribed, tmp_path)
    with open(path, "rb") as fh:
        before = fh.read()
    with pytest.raises(ValueError, match=f"no measured cells.*{empty}=\\[\\]"):
        study.compute(dict(prescribed, **{empty: []}), tmp_path)
    with open(path, "rb") as fh:
        assert fh.read() == before


def test_a_failed_summary_keeps_the_previous_result(prescribed, tmp_path, monkeypatch):
    path = study.compute(prescribed, tmp_path)
    with open(path, "rb") as fh:
        before = fh.read()

    def refuse(rows, p):
        raise ValueError("no summary")

    monkeypatch.setattr(study, "summarise", refuse)
    with pytest.raises(ValueError, match="no summary"):
        study.compute(dict(prescribed, eps=[0.25]), tmp_path)
    with open(path, "rb") as fh:
        assert fh.read() == before


@pytest.mark.parametrize("floor", [float("nan"), float("inf"), 1.0])
def test_the_exactness_check_refuses_a_nonfinite_estimator_and_one_above_EXACT_EPI_TOL(prescribed, tmp_path,
                                                                                     monkeypatch, floor):
    """The exactness check of the exact tuple refuses a NaN or infinite estimator and a finite one above EXACT_EPI_TOL
    (the value 1.0)."""
    monkeypatch.setattr(sine, "estimators", lambda *args: (floor, 0.0))
    with pytest.raises(RuntimeError, match="sine exactness floor failed"):
        study.compute(prescribed, tmp_path)
    assert list(tmp_path.rglob("*.json")) == []
