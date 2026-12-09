"""Scoring of an inventory candidate under frozen mean paths supplied by the caller."""
import numpy as np
import pytest

from mvfbsdej.lqinventory import model
from mvfbsdej.methods import split_sample


def test_score_E_uses_the_supplied_mean_paths_of_X_and_Y():
    """Two zero candidate paths, zero increments and initial values, two steps of 1/4, base coefficients and frozen
    mX = 1, mY = 2 throughout. With m for the supplied mean, rho_X = -b tau = eta m tau = 0.075 per step, so the largest
    cumulative square is 0.15^2 = 0.0225; r_YT = -(QT (0 - 1) + QbarT) = 0.2 gives 0.04; rho_Y = f tau with
    f = -eta mY + Q (0 - mX) + Qbar mX = -0.8 gives 0.4^2 = 0.16; the initial residual is 0. An empirical mean (zero)
    in place of the supplied one would give a different value in every channel but the first."""
    zeros = np.zeros((2, 2))
    md = split_sample.ModelData.in_float32(zeros, zeros, np.zeros(2), 2, 0.25, dict(model.DEFAULT))
    cand = split_sample.Candidate(np.zeros((2, 3)), np.zeros((2, 3)), zeros, zeros)
    fs = split_sample.FrozenStats(stats={"mX": np.ones(3), "mY": 2 * np.ones(3)})
    out = model.score_E(cand, fs, md)
    expected = dict(E_X0=0.0, E_YT=0.04, E_CX=0.0225, E_CY=0.16, E_pi=0.2225)
    assert {k: out[k] for k in expected} == pytest.approx(expected, rel=1e-12, abs=1e-15)
