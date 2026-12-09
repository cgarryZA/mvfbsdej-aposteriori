"""Tests for the LSMC development driver: the held-out half of the regression cloud, the records of failed and diverging
fits, the strict writer and the random streams of the sweep."""
import json
import os

import numpy as np
import pytest

from experiments.linear.lsmc import tuning
from mvfbsdej.methods.lsmc import Fields


def _config(name):
    return next(c for c in tuning.configurations() if tuning.config_name(c) == name)


def test_the_held_out_half_does_not_enter_the_fit(monkeypatch):
    """One step, states (0, 2, 0, 2) at both nodes with mean 1, step 1, G = G_bar = nu = 1 and a zero driver give the
    terminal field 1 + x. With every increment zero the second half is fitted exactly; setting only its Brownian and
    jump increments to 1 and 2 leaves every coefficient unchanged and moves the held-out squared error from round-off
    to (0 + 5 + 20) / 3 = 25/3."""
    monkeypatch.setattr(tuning, "P", dict(G=1.0, G_bar=1.0, nu1=1.0, beta2=0.0, c_bar=0.0))
    monkeypatch.setattr(tuning, "TAU", 1.0)
    X = np.tile([[0.0], [2.0], [0.0], [2.0]], (1, 2))
    m = np.array([1.0, 1.0])
    cloud = dict(dW=np.zeros((4, 1)), dNc=np.zeros((4, 1)))
    f0, mse0, cond0 = tuning.backward(X, m, cloud, "LIN", 0.0)
    moved = dict(dW=np.array([[0.0], [0.0], [1.0], [1.0]]), dNc=np.array([[0.0], [0.0], [2.0], [2.0]]))
    f1, mse1, cond1 = tuning.backward(X, m, moved, "LIN", 0.0)
    assert np.allclose(f0.aY, [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], rtol=0, atol=1e-12)
    for a in ("aY", "aZ", "aU"):
        assert np.array_equal(getattr(f0, a), getattr(f1, a)), a
    assert cond1 == cond0
    assert mse0 == pytest.approx(0.0, abs=1e-12)
    assert mse1 == pytest.approx(25.0 / 3.0, rel=1e-12)


def test_a_failed_fit_is_recorded_as_null_and_stops_the_iteration(tmp_path, monkeypatch):
    """A non-finite regression input fails the first fit: the record holds that one iterate with every diagnostic null
    and the configuration is not stable, though 5 iterations were requested."""
    real = tuning.make_cloud

    def make_cloud(seed, n):
        cloud = real(seed, n)
        cloud["x0"][0] = np.nan
        return cloud

    monkeypatch.setattr(tuning, "make_cloud", make_cloud)
    tuning.sweep(str(tmp_path), iters=5, seeds=[100], configs=[_config("QC_r0_t1")], n_train=4, n_diag=4)
    with open(tmp_path / "QC_r0_t1.json", encoding="utf-8") as fh:
        rec = json.load(fh)["seeds"]["100"]
    assert rec == [dict(k=1, lam=1.0, mse=None, cond=None, max_abs=None,
                        incY=None, incZ=None, incU=None, finite=False)]


def test_a_completed_fit_whose_diagnostic_pass_diverges_keeps_its_finite_diagnostics(monkeypatch):
    """One step, two paths and a finite fit with U-intercept 1e308: the diagnostic pass overflows, so the increments are
    null where undefined (Z does not depend on the state) while the held-out error, condition number and coefficient size of the fit stay recorded."""
    monkeypatch.setattr(tuning, "N", 1)
    monkeypatch.setattr(tuning, "TAU", 1.0)
    fit = Fields(np.zeros((2, 3)), np.zeros((1, 3)), np.array([[1e308, 0.0, 0.0]]))
    monkeypatch.setattr(tuning, "backward", lambda *a: (fit, 1.5, 2.5))
    cloud = dict(x0=np.zeros(2), dW=np.zeros((2, 1)), dNc=np.full((2, 1), 2.0))
    with np.errstate(all="ignore"):
        rec = tuning.run_config(cloud, cloud, "LIN", 0.0, 1.0, 3)
    assert rec == [dict(k=1, lam=1.0, mse=1.5, cond=2.5, max_abs=1e308, incY=None, incZ=0.0, incU=None,
                        finite=False)]


def test_an_unexpected_non_finite_diagnostic_is_not_sanitized(tmp_path, monkeypatch):
    """Only failed or diverged iterates are recorded as null; a non-finite value on a finite iterate reaches the strict
    writer, which publishes nothing."""
    real = tuning.backward
    monkeypatch.setattr(tuning, "backward", lambda *a, **k: real(*a, **k)[:2] + (float("nan"),))
    with pytest.raises(ValueError):
        tuning.sweep(str(tmp_path), iters=1, seeds=[100], configs=[_config("LIN_r0_t0.5")], n_train=4, n_diag=4)
    assert not os.listdir(tmp_path)


def test_development_seeds_whose_clouds_coincide_or_repeat_are_refused_before_any_draw(tmp_path, monkeypatch):
    """Seed 10100 fits on the cloud seeded 30100, which is the diagnostic cloud of seed 100; a repeated seed would count
    twice in the medians. Both are refused naming the roles, with nothing drawn or written."""
    monkeypatch.setattr(tuning, "make_cloud", lambda *a: pytest.fail("a cloud was drawn"))
    cfg = _config("LIN_r0_t1")
    with pytest.raises(ValueError, match=r"seed 30100 is drawn by diagnostic cloud B of development seed 100 and "
                                         r"regression cloud A of development seed 10100"):
        tuning.sweep(str(tmp_path), seeds=[100, 10100], configs=[cfg], n_train=32, n_diag=32)
    with pytest.raises(ValueError, match=r"development seeds \[100\] are requested more than once"):
        tuning.sweep(str(tmp_path), seeds=[100, 100, 101], configs=[cfg], n_train=32, n_diag=32)
    assert not os.listdir(tmp_path)


def test_a_singular_regression_design_is_recorded_as_an_unavailable_condition_number(tmp_path, monkeypatch):
    """One step and four paths all starting at 0: the first two rows fitted at the initial node are (1, 0) twice, so the
    design is singular and its condition number unbounded, recorded as null. The terminal fit and the least-squares
    prediction are still usable, so the iterate and its held-out error stay finite."""
    monkeypatch.setattr(tuning, "P", dict(a_bar=0.0, beta1=0.0, sig0=1.0, h0=1.0, G=1.0, G_bar=0.0, nu1=1.0,
                                            beta2=0.0, c_bar=0.0))
    monkeypatch.setattr(tuning, "N", 1)
    monkeypatch.setattr(tuning, "TAU", 1.0)
    monkeypatch.setattr(tuning, "make_cloud", lambda seed, n: dict(
        x0=np.zeros(4), dW=np.array([[-1.0], [1.0], [-1.0], [1.0]]), dNc=np.array([[-1.0], [0.0], [0.0], [1.0]])))
    tuning.sweep(str(tmp_path), iters=1, seeds=[100], configs=[_config("LIN_r0_t1")], n_train=4, n_diag=4)
    with open(tmp_path / "LIN_r0_t1.json", encoding="utf-8") as fh:
        (row,) = json.load(fh)["seeds"]["100"]
    assert row["finite"] and row["cond"] is None
    assert np.isfinite(row["max_abs"]) and np.isfinite(row["mse"]) and row["mse"] > 0
