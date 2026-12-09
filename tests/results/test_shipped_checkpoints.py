"""For each published cohort: the first and last indexed checkpoint load through the production loader of the installed
PyTorch and evaluate, and the training fields read back for the cohort equal the values the paper states."""
import numpy as np
import pytest
import torch

from experiments import nonlinear_mean, runner
from experiments.common import cohort_runs
from experiments.common.cohorts import make_adapter
from experiments.common.rowchecks import parse_cell_key
from experiments.state_nonlinear import study as state_nonlinear
from mvfbsdej.methods.lsmc import Fields
from mvfbsdej.methods.neural import Net

RESULTS = runner.ROOT / "results"

# Each published cohort with the adapter its study scores it through.
ADAPTERS = {
    "validation": lambda: make_adapter("validation"),
    "lqinventory": lambda: make_adapter("lqinventory"),
    "lsmc": lambda: make_adapter("lsmc"),
    "nonlinear_mean_0": lambda: nonlinear_mean.cohort(0),
    "nonlinear_mean_1": lambda: nonlinear_mean.cohort(1),
    "state_nonlinear": lambda: state_nonlinear._adapter(state_nonlinear.PAPER),
}


def test_every_published_cohort_is_covered():
    assert set(ADAPTERS) == set(cohort_runs.COHORT_DIRS)


@pytest.mark.parametrize("name", sorted(ADAPTERS))
def test_the_first_and_last_committed_checkpoint_load_and_evaluate(name):
    """The index is read and checked as a rescore reads it, then the checkpoints of its first and last cell are
    loaded by the cohort's own loader: a net evaluates two states to finite (Y, Z, U) columns, and LSMC fields have
    the coefficient shapes of the cohort's grid."""
    adapter = ADAPTERS[name]()
    index = cohort_runs.open_cohort(adapter, RESULTS)
    cells = sorted(map(parse_cell_key, index["cells"]))
    for budget, seed in (cells[0], cells[-1]):
        loaded = cohort_runs.load_cell(adapter, RESULTS, "cpu", budget=budget, seed=seed)
        if name == "lsmc":
            assert isinstance(loaded, Fields)
            x = np.array([-0.5, 1.5])
            values = [loaded.y(adapter.N, x), loaded.z(0, x), loaded.u(adapter.N - 1, x)]
            assert all(v.shape == (2,) and np.isfinite(v).all() for v in values)
        else:
            assert isinstance(loaded, Net) and not loaded.training
            with torch.no_grad():
                outputs = loaded(0.5, torch.tensor([[-0.5], [1.5]]))
            assert all(o.shape == (2, 1) and torch.isfinite(o).all() for o in outputs)


@pytest.mark.parametrize("name, want", [
    ("validation", dict(hidden=64, layers=3)),
    ("lqinventory", dict(hidden=64, layers=3)),
    ("lsmc", dict(n_train=32768, theta=0.75)),
    ("nonlinear_mean_0", dict(N=40, hidden=64, layers=3, lr=1e-3, batch=2048)),
    ("nonlinear_mean_1", dict(N=40, hidden=64, layers=3, lr=1e-3, batch=2048)),
    ("state_nonlinear", dict(hidden=64, layers=3)),
])
def test_the_training_settings_recorded_for_each_published_cohort(name, want):
    """The published scores carry no training entry, so the settings come from the index and a checkpoint beside
    them: the network width 64 and the LSMC cloud of 32768 paths that the paper states."""
    assert cohort_runs.recorded_training(RESULTS, name) == want
