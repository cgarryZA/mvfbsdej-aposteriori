"""The cohorts of the scalar linear benchmark: the neural cohort and the frozen Picard/LSMC cohort.

Both draw their driving samples, build their exact reference and score their candidates with
mvfbsdej.linear.model and mvfbsdej.methods.split_sample; a cohort adds how its candidates are trained, saved and
loaded. Its ``evaluation`` is the split_sample.Evaluation that scores a loaded candidate."""
import os

import numpy as np
import torch

from fbsdej_certify import estimator as EST
from mvfbsdej.linear import model
from mvfbsdej.methods import lsmc, neural, split_sample
from mvfbsdej.methods.lsmc import Fields
from ..common.seeds import lsmc_regression_seed, pilot_seed, score_seed
from ..common.cohort_runs import SampledCohort
from ..common.rowchecks import checkpoint_name
from ..common.training import net_from_checkpoint, train_and_checkpoint

LSMC_STEPS = 40

# The frozen production configuration of the LSMC cohort: the linear basis fitted by plain least squares without
# continuation, damping theta and the regression cloud size n_train.
FROZEN = dict(basis="LIN", ridge=0.0, theta=0.75, continuation=False, n_train=32768)


class LinearCohort(SampledCohort):
    """The driving samples and exact reference of the scalar linear benchmark on the grid of N steps, or of a model
    built on it with the coefficients p and the exact reference reference(p, N, tau, dW, dNc, x0)."""

    def __init__(self, name, N, p=model.DEFAULT, reference=model.build_discrete):
        self.name = name
        self.p = dict(p)
        self.N = N
        self.tau = self.p["T"] / N
        self._build_reference = reference

    def _driving(self, seed, n):
        return model.draw_driving(self.p, self.N, self.tau, n, np.random.default_rng(seed))

    def build_reference(self, dW, dNc, x0):
        """The exact discrete Euler tuple on the driving inputs (dW, dNc, x0)."""
        return self._build_reference(self.p, self.N, self.tau, dW, dNc, x0)


def _pilot_stats(net, md):
    """The particle mean path of X under net along md, frozen as {"mX": ...}."""
    return split_sample.FrozenStats(stats={"mX": neural.pilot_mean(net, md)})


def _rollout(net, md, frozen):
    return neural.rollout(net, md, frozen.stats["mX"])


class NeuralLinearCohort(LinearCohort):
    """The neural cohort of the linear benchmark, whose budget axis is the number of Adam steps. A model built on the
    linear benchmark is trained and scored the same way with its own name, coefficients p, exact reference, training
    loss and estimator model scoring_model(p)."""

    # "validation" is the name the published results of this cohort carry (their benchmark entry and directory
    # key); it is kept, although the closed-form sweep once called validation is now linear.discrete.
    def __init__(self, N=40, hidden=64, layers=3, lr=1e-3, batch=2048, *, name="validation", p=model.DEFAULT,
                 reference=model.build_discrete, training_loss=model.training_loss,
                 scoring_model=EST.linear_model):
        super().__init__(name, N, p, reference)
        self.training_loss, self.scoring_model = training_loss, scoring_model
        self.hidden, self.layers, self.lr, self.batch = hidden, layers, lr, batch

    @property
    def evaluation(self):
        """Nets scored by the shared neural evaluation and the linear model's estimator channels and D_pi."""
        return split_sample.Evaluation(
            pilot_stats=_pilot_stats, rollout=_rollout,
            score_E=lambda cand, frozen, md: model.score_E(cand, frozen, md, self.scoring_model),
            true_D=model.true_D)

    def training_settings(self):
        """The settings a cohort is trained with, as recorded in its checkpoint index."""
        return dict(N=self.N, hidden=self.hidden, layers=self.layers, lr=self.lr, batch=self.batch)

    def train_and_checkpoint(self, seed, budgets, ckpt_dir, device):
        return train_and_checkpoint(self, self.p["x0_mean"], self.p["nu1"], seed, budgets, ckpt_dir, device)

    def load_net(self, ck, device):
        return net_from_checkpoint(ck, device, hidden=self.hidden, layers=self.layers)


class LSMCCohort(LinearCohort):
    """Frozen damped-Picard/LSMC producer whose budget axis is the Picard iteration count."""

    training_loss = None   # the producer is fitted by regression, not by an Adam objective
    evaluation = lsmc.EVALUATION
    # Every candidate is scored on the host, whatever device the caller requests: the fields are NumPy arrays.
    scoring_device = "cpu"

    def __init__(self, N=LSMC_STEPS, n_train=FROZEN["n_train"], theta=FROZEN["theta"]):
        super().__init__("lsmc", N)
        self.n_train = int(n_train)
        self.theta = float(theta)

    def training_settings(self):
        """The fit a cohort is produced with, as recorded in its checkpoint index: the frozen configuration with
        this cohort's time grid, cloud size and damping."""
        return dict(FROZEN, N=self.N, n_train=self.n_train, theta=self.theta)

    def stream_roles(self, seeds):
        """The labelled (label, seed) random streams of the training seeds: the regression cloud, the pilot batch A and
        the scoring batch B of each, which must be distinct for the cohort's replicates to be independent."""
        return [(f"{name} of training seed {s}", seed_of(s)) for s in seeds
                for name, seed_of in (("regression cloud", lsmc_regression_seed),
                                      ("pilot batch A", pilot_seed),
                                      ("scoring batch B", score_seed))]

    def _iterate(self, fields, cloud):
        """The fields fitted on every path of cloud = (x0, dW, dNc) after a forward pass under fields. The development
        sweep (lsmc.tuning) holds half of its cloud out, but only to measure the held-out regression error it selects
        the configuration by; production fits on every path, as the paper describes."""
        x0, dW, dNc = cloud
        X, m = lsmc.forward(fields, self.p, self.tau, x0, dW, dNc)
        fit, _, _ = lsmc.backward(X, m, self.p, self.tau, dW, dNc, FROZEN["basis"], FROZEN["ridge"],
                                  n_fit=X.shape[0])
        if fit is None:
            raise RuntimeError("LSMC regression failed: a design or target is not finite or least squares did not "
                               "converge")
        return fit

    def train_and_checkpoint(self, seed, budgets, ckpt_dir, device):
        N = self.N
        rng = np.random.default_rng(lsmc_regression_seed(seed))
        dW, dNc, x0 = model.draw_driving(self.p, N, self.tau, self.n_train, rng)
        cloud = (x0, dW, dNc)
        fields = Fields.zero(N)
        bset, cells = set(budgets), {}
        for k in range(max(budgets) + 1):
            if k in bset:
                path = os.path.join(ckpt_dir, checkpoint_name(k, seed))
                torch.save({"fields": {name: torch.from_numpy(np.array(a, dtype=np.float64))
                                       for name, a in fields.state_dict().items()},
                            "budget": k, "train_seed": seed, "n_train": self.n_train,
                            "theta": self.theta, "cohort": self.name}, path)
                cells[k] = path
            if k == max(budgets):
                break
            fields = fields.mix(self._iterate(fields, cloud), self.theta)
        return cells

    def load_net(self, ck, device):
        """The fields of a checkpoint payload, after checking that it was fitted with this cohort's n_train and theta
        on its time grid: float64 coefficient tensors aY of shape (N + 1, 3) and aZ, aU of shape (N, 3)."""
        for key, want in (("n_train", self.n_train), ("theta", self.theta)):
            if ck.get(key) != want:
                raise ValueError(f"LSMC checkpoint stores {key}={ck.get(key)!r}, but this cohort has {key}={want!r}")
        fields = ck["fields"]
        if sorted(fields) != ["aU", "aY", "aZ"]:
            raise ValueError(f"LSMC checkpoint fields {sorted(fields)} are not aY, aZ and aU")
        arrays = {}
        for name, n_rows in (("aY", self.N + 1), ("aZ", self.N), ("aU", self.N)):
            a = fields[name]
            got = (type(a).__name__, getattr(a, "dtype", None), tuple(getattr(a, "shape", ())))
            if not isinstance(a, torch.Tensor) or a.dtype != torch.float64 or tuple(a.shape) != (n_rows, 3):
                raise ValueError(f"LSMC checkpoint field {name} is {got}, expected a float64 tensor of shape "
                                 f"{(n_rows, 3)} for N={self.N}")
            arrays[name] = a.numpy()
        return Fields(**arrays)
