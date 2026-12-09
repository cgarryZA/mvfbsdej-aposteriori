"""Training of the Net of mvfbsdej.methods.neural: the training losses and the trainer that fits it."""
import pytest
import torch

from mvfbsdej.lqinventory import model
from mvfbsdej import nonlinear_mean
from mvfbsdej.linear.model import training_loss
from mvfbsdej.methods.neural import Net
from mvfbsdej.util import check_unit_horizon
from tests.helpers import tiny_linear_cohort
from experiments.linear.cohorts import NeuralLinearCohort

NAN = float("nan")


@pytest.mark.parametrize("p, N, tau, error, match", [
    ({}, 2, 0.5, KeyError, "T"),
    ({"T": NAN}, 2, 0.5, ValueError, "Model horizon T=nan is not finite"),
    ({"T": 2.0}, 2, 1.0, ValueError, r"Expected N\*tau = 1"),
    ({"T": 2.0}, 2, 0.5, ValueError, "differs from grid horizon"),
    ({"T": 1.0}, 2, NAN, ValueError, r"Grid horizon N\*tau=nan is not finite"),
])
def test_horizon_guard_rejects_a_missing_nonfinite_or_inconsistent_horizon(p, N, tau, error, match):
    with pytest.raises(error, match=match):
        check_unit_horizon(p, N, tau)


class _ScalarNet(torch.nn.Module):
    """Y = theta X with the single trainable scalar theta, and Z = U = 0."""

    def __init__(self, theta):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(theta, dtype=torch.float64))

    def forward(self, t, x):
        return self.theta * x, torch.zeros_like(x), torch.zeros_like(x)


@pytest.mark.parametrize("loss, p", [(model.training_loss, dict(model.DEFAULT)),
                                     (nonlinear_mean.training_loss, nonlinear_mean.params(1))])
def test_training_loss_gradient_in_theta_equals_its_central_difference(loss, p):
    """Two particles at 0 and 2, two half-steps and no increments: autograd's derivative in the one parameter, which
    runs through the empirical means of X and Y, equals the central difference quotient."""
    x0 = torch.tensor([[0.0], [2.0]], dtype=torch.float64)
    zeros = torch.zeros(2, 2, dtype=torch.float64)

    def value(theta):
        return loss(_ScalarNet(theta), p, 2, 0.5, x0, zeros, zeros)

    net = _ScalarNet(0.25)
    loss(net, p, 2, 0.5, x0, zeros, zeros).backward()
    h = 1e-6
    quotient = (value(0.25 + h) - value(0.25 - h)) / (2 * h)
    assert net.theta.grad.item() == pytest.approx(quotient.item(), abs=1e-8)


def test_checkpoints_hold_the_net_after_exactly_their_budget_of_adam_steps(tmp_path):
    """With Adam at learning rate 1/8 on an objective whose gradient in one output bias is exactly 1, every step moves
    that bias by -1/8."""
    ad = tiny_linear_cohort()
    ad.lr = 0.125
    ad.training_loss = lambda net, *args: net.net[-1].bias[0]
    cells = ad.train_and_checkpoint(0, [0, 1, 3], str(tmp_path), "cpu")
    bias = {b: torch.load(path, weights_only=True)["state_dict"]["net.2.bias"][0].item() for b, path in cells.items()}
    assert [bias[b] - bias[0] for b in (1, 3)] == pytest.approx([-0.125, -0.375], abs=1e-6)


def test_the_first_cpu_minibatch_is_drawn_from_the_cpu_minibatch_stream(tmp_path):
    """The four initial states of the first training step are the draws of a generator seeded 3_000_000 + seed, not of
    the initialisation stream of the adjacent seed 1."""
    ad = NeuralLinearCohort(N=1, hidden=4, layers=1, batch=4)
    seen = []

    def loss(net, p, N, tau, x0, dW, dNc):
        seen.append(x0.clone())
        return training_loss(net, p, N, tau, x0, dW, dNc)

    ad.training_loss = loss
    ad.train_and_checkpoint(0, [0, 1], str(tmp_path), "cpu")
    expected = torch.randn(4, 1, generator=torch.Generator().manual_seed(3_000_000))
    assert len(seen) == 1 and torch.equal(seen[0], expected)
    assert not torch.equal(expected, torch.randn(4, 1, generator=torch.Generator().manual_seed(1)))


def test_training_leaves_the_callers_generator_and_keeps_the_seeded_network(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        before = torch.get_rng_state()
        cells = tiny_linear_cohort().train_and_checkpoint(3, [0], str(tmp_path), "cpu")
        assert torch.equal(torch.get_rng_state(), before)
        torch.manual_seed(3)
        seeded = Net(4, 1).state_dict()
    initial = torch.load(cells[0], weights_only=True)["state_dict"]
    assert all(torch.equal(initial[k], seeded[k]) for k in seeded)
