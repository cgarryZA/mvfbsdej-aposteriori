"""The perturbation and scores shared by the feature-mark benchmarks."""
import numpy as np
import pytest

from mvfbsdej.marks import continuous


def test_squared_scores_scale_with_the_square_of_an_all_channel_amplitude():
    p, N = dict(continuous.DEFAULT), 4
    tau = p["T"] / N
    ex = continuous.simulate_exact(p, N, tau, 8, np.random.default_rng(11))
    scores = {}
    for amp in (0.1, 0.3):
        cand = continuous.perturb(ex, "all", amp, N, tau)
        scores[amp] = (continuous.estimators(p, ex, *cand, N, tau)["Epi"], continuous.true_error(p, ex, *cand, N, tau))
    assert scores[0.3][0] == pytest.approx(9.0 * scores[0.1][0], rel=1e-10)
    assert scores[0.3][1] == pytest.approx(9.0 * scores[0.1][1], rel=1e-10)
