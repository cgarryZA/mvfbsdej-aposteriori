"""Worked-equation, paired-draw and cohort checks of the nonlinear-mean jump benchmark."""

import numpy as np
import pytest
import torch

from experiments import nonlinear_mean as NMS
from fbsdej_certify import estimator as EST
from mvfbsdej.methods import neural
from mvfbsdej import nonlinear_mean as nm
from mvfbsdej.linear import model

# One step with T = N = 1, beta1 = beta2 = G = 1, a_bar = c_bar = 0, G_bar = 1/2, initial population mean 1 and law
# strength 1; the law scale 2 / log 3 makes tanh(1 / scale) = 1/2 at the initial mean.
ONE_STEP = dict(model.DEFAULT, T=1.0, beta1=1.0, beta2=1.0, G=1.0, a_bar=0.0, c_bar=0.0, G_bar=0.5, x0_mean=1.0,
                law_strength=1.0, law_scale=2 / np.log(3))

def test_one_reference_step_solves_the_worked_equations():
    """A = (1, 1), m = (1, -1/5), C = (1/5, -1/10): C_0 = (1/2 + C_1) / 2 and m_1 = -C_0 with C_1 = m_1 / 2. On two
    paths with initial states (0, 2), Brownian increments (1/4, -1/4) and compensated jump increments (-1, 1) the
    shifted reference is scored at round-off by the bundled estimator."""
    dW, dNc, x0 = np.array([[0.25], [-0.25]]), np.array([[-1.0], [1.0]]), np.array([0.0, 2.0])
    ex = nm.shift_reference(ONE_STEP, model.build_discrete(ONE_STEP, 1, 1.0, dW, dNc, x0), 1, 1.0)
    np.testing.assert_allclose(ex["A"], [1.0, 1.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ex["m"], [1.0, -0.2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ex["C"], [0.2, -0.1], rtol=0, atol=1e-12)
    residual = EST.certify(nm.model(ONE_STEP), ex["X"], ex["Y"], ex["Z"], ex["U"], np.zeros_like(ex["X"]), ex["dW"],
                           ex["dNc"], 1.0, 1, xi0=ex["X"][:, 0], law=ex["m"])["Epi"]
    assert residual < 1e-24

def test_training_loss_and_scoring_driver_charge_the_law_term_at_its_scale():
    """Zero increments, initial states (0, 2) and a network returning Y = t and Z = U = 0: the terminal contribution is
    5/4, the squared backward defect averaged over both paths is 5 at strength zero and 29/4 at strength one, so the
    totals are 25/4 and 17/2. The law term enters the defect as 1/2 at strength one, which a missing term or a wrong
    scale would change."""
    class Net:
        def __call__(self, t, X):
            return t * torch.ones_like(X), torch.zeros_like(X), torch.zeros_like(X)

    x0 = torch.tensor([[0.0], [2.0]], dtype=torch.float64)
    zeros = torch.zeros(2, 1, dtype=torch.float64)
    X, Y = np.array([[0.0, 0.0], [2.0, 2.0]]), np.array([[0.0, 1.0], [0.0, 1.0]])
    zero = np.zeros((2, 1))
    for strength, total in ((0.0, 25 / 4), (1.0, 17 / 2)):
        p = dict(ONE_STEP, law_strength=strength)
        assert nm.training_loss(Net(), p, 1, 1.0, x0, zeros, zeros).item() == pytest.approx(total, rel=1e-12)
        _, rhoY, _, terminal, _, _ = EST.residuals(nm.model(p), X, Y, zero, zero, np.zeros_like(X), zero, zero, 1.0,
                                                   1, x0.numpy().ravel(), X.mean(0))
        assert np.mean(terminal ** 2) == pytest.approx(5 / 4, rel=1e-12)
        assert np.mean(rhoY ** 2, axis=0).sum() == pytest.approx(total - 5 / 4, rel=1e-12)

@pytest.mark.slow
def test_both_strengths_start_each_seed_from_the_same_network_and_first_batch(tmp_path, monkeypatch):
    """Record the initial network and the (x0, dW, dNc) that the real trainer hands the loss at each strength. Each
    record is attributed to the seed whose initial network it holds, not by call order; the two strengths agree within a
    seed and the seeds differ."""
    calls, loss = [], nm.training_loss

    def record(net, p, N, tau, x0, dW, dNc):
        calls.append((p["law_strength"], {k: v.clone() for k, v in net.state_dict().items()}, (x0, dW, dNc)))
        return loss(net, p, N, tau, x0, dW, dNc)

    monkeypatch.setattr(nm, "training_loss", record)
    settings = dict(NMS.PAPER, seeds=[0, 1], budgets=[0, 1], N=4, batch=8)
    NMS.train(settings, str(tmp_path), "cpu")
    adapter = NMS._adapter(settings, 0)
    initial = {s: neural.initial_net(adapter.hidden, adapter.layers, s).state_dict() for s in settings["seeds"]}
    batches = {}
    for strength, state, batch in calls:
        seed, = [s for s in initial if all(torch.equal(state[n], initial[s][n]) for n in state)]
        batches[(strength, seed)] = batch
    assert sorted(batches) == [(0.0, 0), (0.0, 1), (1.0, 0), (1.0, 1)] and len(calls) == 4
    for seed in settings["seeds"]:
        assert all(torch.equal(a, b) for a, b in zip(batches[(0.0, seed)], batches[(1.0, seed)]))
    assert not torch.equal(batches[(0.0, 0)][1], batches[(0.0, 1)][1])
