"""Tests for the frozen Picard/LSMC cohort: the fitted checkpoints, the restricted loader, scoring against a frozen pilot,
failed fits, the float32 batches and the random streams of a cohort."""
import numpy as np
import pytest
import torch

from experiments.linear.cohorts import LSMCCohort
from mvfbsdej.linear import model
from mvfbsdej.methods import split_sample
from experiments.common import cohort_runs
from mvfbsdej.methods.lsmc import Fields


def test_two_budget_fit_on_four_prescribed_paths_has_the_hand_computed_coefficients(tmp_path, monkeypatch):
    """One step, four paths, damping 3/4. Starting from zero fields the first fit is aY = (0, 2 | 0, 1), aZ = (3/4, -1/4),
    aU = (1/2, -1/2) at the two nodes, so budget 1 holds 3/4 of it. The second forward pass moves the states to
    (1, 0, -5/8, -3/8), which gives the second fit aY = (0, 1/2 | 0, 1), aZ = (-3/16, 5/16), aU = (-1/4, 1/4) and
    the budget-2 coefficients below. Every iterate must fit the one cloud drawn for the run."""
    x0 = np.array([-1.0, -1.0, 1.0, 1.0])
    dW = np.array([[-1.0], [1.0], [-1.0], [1.0]])
    dNc = np.array([[-1.0], [1.0], [0.0], [0.0]])
    draws = []

    def draw(p, N, tau, n, rng):
        draws.append(n)
        return (dW, dNc, x0) if len(draws) == 1 else (-dW, 2.0 * dNc + 1.0, x0 + 3.0)

    monkeypatch.setattr(model, "draw_driving", draw)
    ad = LSMCCohort(N=1, n_train=4)
    cells = ad.train_and_checkpoint(0, [1, 2], str(tmp_path), "cpu")
    assert draws == [4]
    want = {1: dict(aY=[[0, 1.5, 0], [0, 0.75, 0]], aZ=[[9 / 16, -3 / 16, 0]], aU=[[3 / 8, -3 / 8, 0]]),
            2: dict(aY=[[0, 0.75, 0], [0, 15 / 16, 0]], aZ=[[0, 3 / 16, 0]], aU=[[-3 / 32, 3 / 32, 0]])}
    for budget in (1, 2):
        ck = torch.load(cells[budget], weights_only=True)
        f = ad.load_net(ck, "cpu")
        assert (ck["budget"], ck["train_seed"], ck["n_train"], ck["theta"]) == (budget, 0, 4, 0.75)
        for name in ("aY", "aZ", "aU"):
            assert ck["fields"][name].dtype == torch.float64 and getattr(f, name).dtype == np.float64
            assert np.array_equal(getattr(f, name), ck["fields"][name].numpy())
            assert np.allclose(getattr(f, name), want[budget][name], rtol=0, atol=1e-12), (budget, name)


def _payload(ad, n_rows=None):
    """A checkpoint payload of cohort ad whose coefficient arrays hold distinct values, with the given row counts of
    aY, aZ and aU overriding the correct ones."""
    N = ad.N
    rows = {"aY": N + 1, "aZ": N, "aU": N, **(n_rows or {})}
    return {"fields": {k: torch.arange(3 * n, dtype=torch.float64).reshape(n, 3) + j
                       for j, (k, n) in enumerate(rows.items())},
            "budget": 0, "train_seed": 0, "n_train": ad.n_train, "theta": ad.theta}


def test_a_checkpoint_fitted_on_another_time_grid_is_refused_at_load():
    """The valid payload round-trips value for value; a Y array with one extra time row would put an interior value at
    the terminal node and is refused."""
    ad = LSMCCohort(N=1, n_train=4)
    ck = _payload(ad)
    f = ad.load_net(ck, "cpu")
    for name in ("aY", "aZ", "aU"):
        assert getattr(f, name).dtype == np.float64 and np.array_equal(getattr(f, name), ck["fields"][name].numpy())
    assert f.aY.shape == (2, 3) and f.aZ.shape == f.aU.shape == (1, 3)
    with pytest.raises(ValueError, match=r"field aY .*\(2, 3\) for N=1"):
        ad.load_net(_payload(ad, dict(aY=3)), "cpu")


@pytest.mark.parametrize("key, value", [("n_train", 8), ("theta", 1.0)])
def test_a_checkpoint_of_another_configuration_is_refused_at_load(key, value):
    """A payload with a wrong training-cloud size or a wrong damping is refused, its other metadata being valid."""
    ad = LSMCCohort(N=1, n_train=4)
    with pytest.raises(ValueError, match=f"stores {key}="):
        ad.load_net(dict(_payload(ad), **{key: value}), "cpu")


def test_a_frozen_pilot_batch_scores_a_different_scoring_batch():
    """Y_0 = 0, Y_1(x) = x, Z = 1/4, U = -1/2. A pilot starting at 5 with zero increments freezes the means (5, 6);
    the scoring path from -2 with increments (2, 1) then ends at 0.5, so the forward channel is 0, the backward
    channel 1/4 and the total 1.69."""
    ad = LSMCCohort(N=1, n_train=4)
    f = Fields(np.array([[0.0, 0, 0], [0, 1.0, 0]]), np.array([[0.25, 0, 0]]), np.array([[-0.5, 0, 0]]))

    def batch(x0, dW, dNc):
        return split_sample.ModelData.in_float32(np.array([[dW]]), np.array([[dNc]]), np.array([x0]), 1, ad.tau, ad.p)

    pilot, scoring = batch(5.0, 0.0, 0.0), batch(-2.0, 2.0, 1.0)
    fs = ad.evaluation.pilot_stats(f, pilot)
    assert np.allclose(fs.stats["mX"], [5.0, 6.0], rtol=0, atol=1e-12)
    cand = ad.evaluation.rollout(f, scoring, fs)
    assert np.allclose(cand.Xh, [[-2.0, 0.5]], rtol=0, atol=1e-6)
    ch = ad.evaluation.score_E(cand, fs, scoring)
    assert ch["E_CX"] == pytest.approx(0.0, abs=1e-12)
    assert ch["E_CY"] == pytest.approx(0.25, rel=1e-6)
    assert ch["E_pi"] == pytest.approx(1.69, rel=1e-6)


def test_a_non_finite_fit_input_stops_the_run_before_the_checkpoint_is_published(tmp_path, monkeypatch):
    real = model.draw_driving

    def draw(*a):
        dW, dNc, x0 = real(*a)
        x0[1] = np.nan
        return dW, dNc, x0

    monkeypatch.setattr(model, "draw_driving", draw)
    with pytest.raises(RuntimeError, match="LSMC regression failed"):
        LSMCCohort(N=2, n_train=8).train_and_checkpoint(0, [1], str(tmp_path), "cpu")
    assert list(tmp_path.iterdir()) == []


def test_the_driving_samples_are_the_float32_rounding_of_the_draws_and_are_scored_on_the_host():
    """Both batch constructors give NumPy float32 copies of the driving inputs the exact reference is built from, and
    the cohort is scored on the host."""
    ad = LSMCCohort(N=4, n_train=4)
    md, exact = ad.make_batch(7, 4)
    assert ad.scoring_device == "cpu"
    for name, want in (("dW", exact["dW"]), ("dNc", exact["dNc"]), ("x0", exact["X"][:, 0])):
        got = getattr(md, name)
        assert isinstance(got, np.ndarray) and got.dtype == np.float32
        assert np.array_equal(got, want.astype(np.float32))
        assert np.array_equal(got, getattr(ad.make_model_batch(7, 4), name))
    assert not np.array_equal(md.dW, exact["dW"])


def test_a_regression_cloud_that_is_another_seeds_scoring_batch_is_refused_before_anything_is_drawn(tmp_path, monkeypatch):
    """Training seed 8990000 fits on the cloud seeded 9000000, which is the scoring batch of training seed 0. Both
    entries refuse the cohort naming the two roles, before a path is drawn or a file is written."""
    ad = LSMCCohort(N=1, n_train=4)
    for method in ("train_and_checkpoint", "make_batch", "make_model_batch"):
        monkeypatch.setattr(ad, method, lambda *a, **k: pytest.fail("a stream was used"))
    match = r"seed 9000000 is drawn by regression cloud of training seed 8990000 and scoring batch B of training seed 0"
    with pytest.raises(ValueError, match=match):
        cohort_runs.train_cohort(ad, [8990000, 0], [1], str(tmp_path), "cpu")
    index = {"cells": {"1_8990000": {}, "1_0": {}}}
    with pytest.raises(ValueError, match=match):
        cohort_runs.scored_artifact(ad, index, 4, 4, str(tmp_path), "cpu")
    assert list(tmp_path.iterdir()) == []
