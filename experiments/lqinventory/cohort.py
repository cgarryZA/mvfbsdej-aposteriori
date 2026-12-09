"""The neural cohort of the inventory benchmark that split_sample_cohorts trains and scores."""
import numpy as np

from mvfbsdej.lqinventory import model
from mvfbsdej.methods import neural, split_sample
from ..common.cohort_runs import SampledCohort
from ..common.training import net_from_checkpoint, train_and_checkpoint


def _inventory_pilot_stats(net, md):
    """The particle means of X and Y under net along md, frozen as {"mX": ..., "mY": ...}."""
    mX, mY = neural.inventory_pilot_means(net, md)
    return split_sample.FrozenStats(stats={"mX": mX, "mY": mY})


def _inventory_rollout(net, md, frozen):
    return neural.inventory_rollout(net, md, frozen.stats["mX"])


class InventoryCohort(SampledCohort):
    """The neural cohort of the inventory benchmark, whose budget axis is the number of Adam steps. Its candidates are
    scored under the frozen means of both X and Y, and its scored rows carry the components of D_pi."""

    name = "lqinventory"
    training_loss = staticmethod(model.training_loss)
    evaluation = split_sample.Evaluation(pilot_stats=_inventory_pilot_stats, rollout=_inventory_rollout,
                                         score_E=model.score_E, true_D=model.true_D, true_D_parts=model.true_D_parts)

    def __init__(self, N=40, hidden=64, layers=3, lr=1e-3, batch=2048):
        self.p = dict(model.DEFAULT)
        self.N = N
        self.tau = self.p["T"] / N
        self.hidden, self.layers, self.lr, self.batch = hidden, layers, lr, batch

    def training_settings(self):
        """The settings a cohort is trained with, as recorded in its checkpoint index."""
        return dict(N=self.N, hidden=self.hidden, layers=self.layers, lr=self.lr, batch=self.batch)

    def train_and_checkpoint(self, seed, budgets, ckpt_dir, device):
        return train_and_checkpoint(self, self.p["m0"], self.p["nu"], seed, budgets, ckpt_dir, device)

    def load_net(self, ck, device):
        return net_from_checkpoint(ck, device, hidden=self.hidden, layers=self.layers)

    def _driving(self, seed, n):
        noise = model.simulate_noise(self.p, self.N, self.tau, n, np.random.default_rng(seed))
        return noise["dW"], noise["dNc"], noise["x0"]

    def build_reference(self, dW, dNc, x0):
        """The exact discrete tuple on the driving inputs (dW, dNc, x0)."""
        return model.build_reference(self.p, self.N, self.tau, dW, dNc, x0)
