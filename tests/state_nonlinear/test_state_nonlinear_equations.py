"""The state-nonlinear model arithmetic on a two-step worked example: the tanh rollout with its terminal network
evaluation and the mesh-scaled backward loss, against residuals calculated by hand.

N = 2, tau = 1/2, x0 = 1/2, sigma = 1/4, h = 3/4, Brownian increments (1, -1) and compensated jump increments
(-1/2, 1/2). The network returns Y = atanh(1/2) on the two interior calls and Y = 1 on the terminal call, with
Z = 1/4 and U = -1/2, so X visits 1/2 - 1/4 + 1/4 - 3/8 = 1/8 and then 1/8 - 1/4 - 1/4 + 3/8 = 0."""
import math

import numpy as np
import pytest
import torch

from mvfbsdej.methods import neural, split_sample
from mvfbsdej import state_nonlinear as SN

N, TAU = 2, 0.5
P = dict(SN.DEFAULT, sig0=0.25, h0=0.75)
DW, DNC, X0 = np.array([[1.0, -1.0]]), np.array([[-0.5, 0.5]]), np.array([0.5])
INTERIOR_Y = math.atanh(0.5)


class _Net(torch.nn.Module):
    """A CPU network that returns (Y, Z, U) = (atanh(1/2), 1/4, -1/2) at times below 1 and Y = 1 at time 1."""

    def __init__(self, dtype):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros((), dtype=dtype))

    def forward(self, t, X):
        full = lambda v: torch.full_like(X, v, dtype=self.w.dtype)
        return full(1.0 if t == 1.0 else INTERIOR_Y), full(0.25), full(-0.5)


def test_rollout_follows_the_tanh_drift_and_evaluates_the_terminal_network():
    md = split_sample.ModelData.in_float32(DW, DNC, X0, N, TAU, P)
    cand = neural.state_nonlinear_rollout(_Net(torch.float32), md)
    for got, want in ((cand.Xh, [0.5, 0.125, 0.0]), (cand.Yh, [INTERIOR_Y, INTERIOR_Y, 1.0]),
                      (cand.Zh, [0.25, 0.25]), (cand.Uh, [-0.5, -0.5])):
        np.testing.assert_allclose(got, [want], rtol=0, atol=1e-6)


def test_backward_loss_is_the_mesh_scaled_sum_of_squared_residuals_plus_the_terminal_mismatch():
    """The residuals are Y_{i+1} - Y_i + tau f(X_i) - Z dW_i - U dN_i, approximately -0.134470710685 and
    1.044282106109; the loss is (1 / tau) times their squares plus (Y_N - g(X_N))^2 = 1."""
    t = lambda a: torch.tensor(np.asarray(a, float))
    loss = float(SN.training_loss(_Net(torch.float64), P, N, TAU, t(X0[:, None]), t(DW), t(DNC)))
    assert loss == pytest.approx(2 * (0.134470710685 ** 2 + 1.044282106109 ** 2) + 1, rel=1e-10)
    assert loss == pytest.approx(3.2172149783425037, rel=1e-13)
