"""The frozen pilot payload and the batches a pilot and a score are drawn from."""
import numpy as np
import pytest
import torch

from experiments.linear.cohorts import NeuralLinearCohort
from experiments.lqinventory.cohort import InventoryCohort
from mvfbsdej.methods import split_sample
from experiments.common import cohort_runs


@pytest.mark.parametrize("adapter", [NeuralLinearCohort, InventoryCohort])
def test_the_model_batch_and_the_reference_batch_of_a_draw_share_every_driving_input(adapter):
    """make_model_batch (the pilot's) and make_batch (the score's, with its exact reference) of one seed draw the same
    initial conditions, Brownian increments and jump increments, and the reference is built from them."""
    ad = adapter()
    pilot = ad.make_model_batch(11, 16)
    score, exact = ad.make_batch(11, 16)
    for name in ("dW", "dNc", "x0"):
        assert np.array_equal(getattr(pilot, name), getattr(score, name))
    assert np.array_equal(exact["dW"].astype(np.float32), score.dW)
    assert np.array_equal(exact["dNc"].astype(np.float32), score.dNc)
    assert np.array_equal(exact["X"][:, 0].astype(np.float32), score.x0)
    assert not np.array_equal(pilot.dW, ad.make_model_batch(12, 16).dW)


def test_a_frozen_payload_copies_its_source_and_exposes_read_only_contents():
    source = np.array([1.0, 2.0])
    fs = split_sample.FrozenStats(stats={"mX": source})
    source[0] = 99.0
    assert fs.stats["mX"].tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="read-only"):
        fs.stats["mX"][0] = 5.0
    with pytest.raises(TypeError, match="does not support item assignment"):
        fs.stats["mX"] = np.zeros(2)


def test_the_payload_attribute_cannot_be_replaced_after_construction():
    fs = split_sample.FrozenStats(stats={"mX": np.zeros(2)})
    with pytest.raises(AttributeError):
        fs.stats = {"mX": np.array([4.0, 4.0])}
    assert fs.stats["mX"].tolist() == [0.0, 0.0]


class _TamperAdapter:
    """A one-step adapter whose rollout runs ``tamper(frozen)`` on the pilot payload before using the pilot mean."""
    name = "tamper"

    def __init__(self, tamper=lambda fs: None):
        self.tamper = tamper

    @property
    def evaluation(self):
        return self

    def pilot_stats(self, net, md):
        return split_sample.FrozenStats(stats={"mX": np.zeros(2)})

    def rollout(self, net, md, fs):
        self.tamper(fs)
        m = fs.stats["mX"]
        X = np.stack([m, m + 1.0], 1).astype(np.float32)
        return split_sample.Candidate(X, X, X[:, :1], X[:, :1])

    def score_E(self, cand, fs, md):
        return dict(E_pi=float(np.mean(fs.stats["mX"])))

    def true_D(self, cand, exact, md):
        return 0.0


def _score(adapter):
    return cohort_runs._score_cell(adapter, None, object(), object(), None, "1_0", 1, 0)


def test_an_untouched_payload_is_scored_from_the_pilot_statistics():
    assert _score(_TamperAdapter())["E_pi_plugin"] == 0.0


@pytest.mark.parametrize("tamper, error", [
    (lambda fs: setattr(fs, "stats", {"mX": np.array([4.0, 4.0])}), AttributeError),
    (lambda fs: fs.stats.__setitem__("mX", np.array([4.0, 4.0])), AttributeError),
    (lambda fs: fs.stats["mX"].__setitem__(0, 4.0), ValueError)],
    ids=["rebind", "replace", "write"])
def test_replacing_a_pilot_statistic_during_rollout_stops_the_cell_before_a_row_is_made(tamper, error):
    """The refusals are Python's and NumPy's own, for a read-only property, mapping and array; only their types are
    part of this project's behaviour."""
    with pytest.raises(error):
        _score(_TamperAdapter(tamper))


class _ZeroNet(torch.nn.Module):
    """A candidate on the CPU whose outputs are zero at every node."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(()))

    def forward(self, t, x):
        zero = torch.zeros_like(x)
        return zero, zero, zero


def test_scoring_uses_the_pilot_means_and_not_the_scoring_batch_own():
    """One step, default coefficients, zero network outputs and zero increments. The pilot starts at (4, 6) and the
    scoring paths at (-3, -1): the frozen means are (5, 6), the terminal scoring states are (-2, 0), and the
    estimator components E_X0, E_YT, E_CX, E_CY are 0, 1.04, 0 and 2, summing to 3.04. Scoring the same candidate
    with its own means (-2, -1) instead gives a forward component E_CX of 1.96."""
    ad = NeuralLinearCohort(N=1)
    zeros = np.zeros((2, 1))
    pilot = split_sample.ModelData.in_float32(zeros, zeros, np.array([4.0, 6.0]), 1, ad.tau, ad.p)
    md = split_sample.ModelData.in_float32(zeros, zeros, np.array([-3.0, -1.0]), 1, ad.tau, ad.p)
    fs = ad.evaluation.pilot_stats(_ZeroNet(), pilot)
    np.testing.assert_allclose(fs.stats["mX"], [5.0, 6.0], atol=1e-6)
    cand = ad.evaluation.rollout(_ZeroNet(), md, fs)
    np.testing.assert_allclose(cand.Xh, [[-3.0, -2.0], [-1.0, 0.0]], atol=1e-6)
    ch = ad.evaluation.score_E(cand, fs, md)
    got = [ch[k] for k in ("E_X0", "E_YT", "E_CX", "E_CY")]
    np.testing.assert_allclose(got, [0.0, 1.04, 0.0, 2.0], atol=1e-6)
    assert ch["E_pi"] == pytest.approx(3.04, abs=1e-6)
    own = ad.evaluation.score_E(cand, split_sample.FrozenStats(stats={"mX": cand.Xh.mean(0).astype(float)}), md)
    assert own["E_CX"] == pytest.approx(1.96, abs=1e-6)
