"""Checkpoint cohorts: index writing and checked reading, cell paths, requested seeds and budgets, training settings and
the identity a stored checkpoint must have. Every file lives under tmp_path."""
from pathlib import Path
import os

import pytest
import torch

from experiments.state_nonlinear import study
from experiments.common import results_io, cohort_runs
from experiments.linear.cohorts import NeuralLinearCohort
from tests.helpers import files_under, tiny_linear_cohort
from experiments.common.rowchecks import checkpoint_relpath


class _Adapter:
    """Minimal Cohort stub: each checkpoint is a few bytes; it counts how often it trained."""
    name = "state_nonlinear"

    def __init__(self):
        self.trained = 0

    def train_and_checkpoint(self, seed, budgets, ckdir, device):
        self.trained += 1
        cells = {}
        for b in budgets:
            cells[b] = os.path.join(ckdir, f"{b}_{seed}.pt")
            with open(cells[b], "wb") as fh:
                fh.write(f"weights-{b}-{seed}".encode())
        return cells


def _index(res, seeds, budgets, adapter=None):
    return cohort_runs.train_cohort(adapter or _Adapter(), seeds, budgets, str(res), "cpu")


def _edit_index(res, name, change):
    path = os.path.join(cohort_runs.cohort_path(str(res), name), "checkpoints.json")
    index = results_io.read_json(path)
    change(index)
    results_io.write_json(path, index)


def test_an_index_reads_back_without_training_or_touching_checkpoint_bytes_in_any_order(tmp_path):
    idx = _index(tmp_path, [1, 0], [3, 1])
    ckdir = os.path.join(cohort_runs.cohort_path(tmp_path, "state_nonlinear"), "ckpt")
    before = {f: Path(os.path.join(ckdir, f)).read_bytes() for f in os.listdir(ckdir)}
    reader = _Adapter()
    assert (cohort_runs.read_index(reader, [0, 1], [1, 3], str(tmp_path)) == idx
            == cohort_runs.open_cohort(reader, str(tmp_path)))
    assert idx["cells"]["3_1"]["path"] == "ckpt/3_1.pt"
    assert reader.trained == 0
    assert {f: Path(os.path.join(ckdir, f)).read_bytes() for f in os.listdir(ckdir)} == before


def test_reading_requires_the_exact_requested_cohort(tmp_path):
    _index(tmp_path, [0], [1, 2])
    for seeds, budgets in (([0, 1], [1, 2]), ([0], [1])):
        with pytest.raises(ValueError, match="requested cohort"):
            cohort_runs.read_index(_Adapter(), seeds, budgets, str(tmp_path))


def test_reading_without_an_index_fails_and_creates_nothing(tmp_path):
    with pytest.raises(FileNotFoundError, match="no checkpoint index"):
        cohort_runs.read_index(_Adapter(), [0], [1], str(tmp_path / "absent"))
    assert not (tmp_path / "absent").exists()


def test_each_cell_has_one_derived_checkpoint_path():
    assert checkpoint_relpath(30, 9) == "ckpt/30_9.pt"
    assert cohort_runs.checkpoint_path("res", "lsmc", 30, 9) == os.path.join(
        "res", "linear", "lsmc", "ckpt", "30_9.pt")


def test_reading_rejects_a_cell_that_records_another_cells_checkpoint(tmp_path):
    _index(tmp_path, [0], [1, 2])
    _edit_index(tmp_path, "state_nonlinear",
                lambda d: d["cells"]["2_0"].update(path="ckpt/1_0.pt"))
    for read in (lambda: cohort_runs.read_index(_Adapter(), [0], [1, 2], str(tmp_path)),
                 lambda: cohort_runs.open_cohort(_Adapter(), str(tmp_path))):
        with pytest.raises(ValueError, match="records .* for cell 2_0"):
            read()


def test_training_refuses_a_checkpoint_saved_away_from_its_cell_path(tmp_path):
    class Misplaced(_Adapter):
        def train_and_checkpoint(self, seed, budgets, ckdir, device):
            cells = super().train_and_checkpoint(seed, budgets, ckdir, device)
            return {**cells, budgets[0]: cells[budgets[-1]]}
    with pytest.raises(ValueError, match="was saved at"):
        cohort_runs.train_cohort(Misplaced(), [0], [1, 2], str(tmp_path), "cpu")


def test_a_repeated_seed_fails_before_training_and_a_repeated_budget_in_a_saved_index_fails_on_read(tmp_path):
    a = _Adapter()
    with pytest.raises(ValueError, match=r"repeated seeds \[0\]"):
        cohort_runs.train_cohort(a, [0, 0, 1], [0], str(tmp_path), "cpu")
    assert a.trained == 0 and files_under(tmp_path) == []
    _index(tmp_path, [0, 1], [1, 3])
    _edit_index(tmp_path, "state_nonlinear", lambda d: d["_config"].update(budgets=[3, 1, 3]))
    for read in (lambda: cohort_runs.open_cohort(_Adapter(), str(tmp_path)),
                 lambda: cohort_runs.read_index(_Adapter(), [0, 1], [1, 3], str(tmp_path))):
        with pytest.raises(ValueError, match=r"repeated budgets \[3\]"):
            read()


@pytest.mark.parametrize("seeds", [[False], [True], [0.5], [1.0], [-1], [0, 1, 1]])
def test_a_requested_seed_that_is_not_a_distinct_nonnegative_integer_fails_before_anything_is_written(tmp_path, seeds):
    a = _Adapter()
    match = "not nonnegative integers|repeated seeds"
    with pytest.raises(ValueError, match=match):
        cohort_runs.train_cohort(a, seeds, [0], str(tmp_path), "cpu")
    assert a.trained == 0 and files_under(tmp_path) == []
    with pytest.raises(ValueError, match=match):
        study.train(dict(study.PAPER, seeds=seeds), tmp_path / "state", "cpu")
    assert files_under(tmp_path) == []


def test_integer_zero_and_budgets_out_of_order_are_valid_requests(tmp_path):
    assert sorted(_index(tmp_path, [0], [3, 0, 1])["cells"]) == ["0_0", "1_0", "3_0"]


def test_a_cpu_seed_outside_the_device_range_stops_a_neural_retry_before_the_first_checkpoint_is_replaced(tmp_path):
    """Seed 0 would finish with the new learning rate before seed 3000000 failed its CPU minibatch range check."""
    _index(tmp_path, [0], [0, 1], tiny_linear_cohort(lr=0.001))
    index_path = os.path.join(cohort_runs.cohort_path(tmp_path, "validation"), "checkpoints.json")
    weights = cohort_runs.checkpoint_path(tmp_path, "validation", 1, 0)
    before = [Path(p).read_bytes() for p in (index_path, weights)]
    with pytest.raises(ValueError, match="below 3000000"):
        _index(tmp_path, [0, 3_000_000], [0, 1], tiny_linear_cohort(lr=0.1))
    assert [Path(p).read_bytes() for p in (index_path, weights)] == before


def test_a_numpy_only_cohort_keeps_the_whole_seed_space(tmp_path):
    assert sorted(_index(tmp_path, [3_000_000], [0])["cells"]) == ["0_3000000"]


def test_a_cohort_records_its_training_settings_and_is_read_only_by_a_matching_adapter(tmp_path):
    trained = tiny_linear_cohort()
    index = _index(tmp_path, [0], [0, 1], trained)
    assert index["_config"]["training"] == dict(N=4, hidden=4, layers=1, lr=1e-3, batch=8)
    assert cohort_runs.read_index(trained, [0], [0, 1], str(tmp_path)) == index
    other = NeuralLinearCohort(N=4, hidden=4, layers=1, batch=16)
    for read in (lambda: cohort_runs.read_index(other, [0], [0, 1], str(tmp_path)),
                 lambda: cohort_runs.open_cohort(other, str(tmp_path))):
        with pytest.raises(ValueError, match=r"records the training settings .*'batch': 8.*'batch': 16"):
            read()
    _edit_index(tmp_path, "validation", lambda d: d["_config"].pop("training"))     # an index from before the settings
    cohort_runs.read_index(other, [0], [0, 1], str(tmp_path))


def _saved_checkpoint(tmp_path, **change):
    """The budget-zero checkpoint of a tiny neural cohort, with the fields of change replaced (None removes one)."""
    _index(tmp_path, [0], [0], tiny_linear_cohort())
    path = cohort_runs.checkpoint_path(tmp_path, "validation", 0, 0)
    ck = torch.load(path, weights_only=True)
    for k, v in change.items():
        ck.pop(k) if v is None else ck.__setitem__(k, v)
    torch.save(ck, path)
    return ck


def test_a_checkpoint_names_its_cohort_and_one_without_the_field_still_loads(tmp_path):
    assert _saved_checkpoint(tmp_path)["cohort"] == "validation"
    cohort_runs.load_cell(tiny_linear_cohort(), str(tmp_path), "cpu", budget=0, seed=0)
    _saved_checkpoint(tmp_path, cohort="nonlinear_mean_0")
    with pytest.raises(ValueError, match="was trained for the cohort 'nonlinear_mean_0', not 'validation'"):
        cohort_runs.load_cell(tiny_linear_cohort(), str(tmp_path), "cpu", budget=0, seed=0)
    _saved_checkpoint(tmp_path, cohort=None)
    cohort_runs.load_cell(tiny_linear_cohort(), str(tmp_path), "cpu", budget=0, seed=0)


def test_a_checkpoint_storing_another_budget_is_refused_at_load(tmp_path):
    _saved_checkpoint(tmp_path, budget=99)
    with pytest.raises(ValueError, match=r"checkpoint metadata mismatch at 0_0: .* stores budget=99 but the cell is labelled 0"):
        cohort_runs.load_cell(tiny_linear_cohort(), str(tmp_path), "cpu", budget=0, seed=0)


def test_a_checkpoint_of_another_network_architecture_is_refused_at_load(tmp_path):
    ck = _saved_checkpoint(tmp_path)
    tiny_linear_cohort().load_net(ck, "cpu")
    with pytest.raises(ValueError, match="checkpoint stores hidden=4, layers=1, but the adapter has hidden=8"):
        NeuralLinearCohort(N=4, hidden=8, layers=1, batch=8).load_net(ck, "cpu")


def test_loading_a_cpu_checkpoint_installs_its_weights_and_leaves_the_callers_generator(tmp_path):
    adapter = tiny_linear_cohort()
    cohort_runs.train_cohort(adapter, [0], [0, 1], str(tmp_path), "cpu")
    saved = torch.load(cohort_runs.checkpoint_path(str(tmp_path), "validation", 1, 0), weights_only=True)["state_dict"]
    with torch.random.fork_rng(devices=[]):
        before = torch.get_rng_state()
        net = cohort_runs.load_cell(adapter, str(tmp_path), "cpu", budget=1, seed=0)
        assert torch.equal(torch.get_rng_state(), before)
    assert not net.training
    assert all(torch.equal(v, saved[k]) for k, v in net.state_dict().items())


def test_recorded_training_comes_from_the_scores_else_from_the_index_and_a_checkpoint(tmp_path):
    """A width-4 cohort trained with batch 8. Its scores carry the settings of the index and of the checkpoints; with
    that entry removed, as in scores written before it was recorded, the same settings are read from the index and
    the first checkpoint. An index that contradicts its checkpoint is refused, and without the checkpoint the reader
    says what is missing."""
    adapter = tiny_linear_cohort()
    index = _index(tmp_path, [0], [0], adapter)
    art = cohort_runs.score_cohort(adapter, index, 4, 4, str(tmp_path), str(tmp_path), "cpu")
    want = dict(N=4, hidden=4, layers=1, lr=1e-3, batch=8)
    assert art["training"] == want == cohort_runs.recorded_training(tmp_path, "validation")

    scores = cohort_runs.scores_path(tmp_path, "validation")
    del art["training"]
    results_io.write_json(scores, art)
    assert cohort_runs.recorded_training(tmp_path, "validation") == want

    _edit_index(tmp_path, "validation", lambda idx: idx["_config"]["training"].update(hidden=64))
    with pytest.raises(ValueError, match=r"different training settings.*'hidden': \(64, 4\)"):
        cohort_runs.recorded_training(tmp_path, "validation")
    os.remove(cohort_runs.checkpoint_path(tmp_path, "validation", 0, 0))
    with pytest.raises(FileNotFoundError, match="records no training settings and the checkpoint"):
        cohort_runs.recorded_training(tmp_path, "validation")
