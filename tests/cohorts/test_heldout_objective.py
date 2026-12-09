"""The held-out objective study on tiny local cohorts: pairing of checkpoints with their own objective on one held-out
batch."""
from types import SimpleNamespace

import numpy as np

from experiments.common import results_io, cohort_runs
from experiments.solver_comparisons import heldout_objective as H

NET_SCALE = {"validation": 1.0, "lqinventory": 1000.0}


class _ModelDataOnly:
    """An adapter that exposes only the model-data path: any exact-reference access raises AttributeError. Its batch
    records the seed it was drawn with and its objective is scale * (100 * budget + train seed + the batch's draw)."""

    p, N, tau = None, 1, None

    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def make_model_batch(self, seed, n):
        self.calls.append((self.name, seed, n))
        return SimpleNamespace(x0=np.array([float(seed), 0.0]), dW=None, dNc=None)

    def training_loss(self, net, p, N, tau, x0, dW, dNc):
        return NET_SCALE[self.name] * (100 * net["budget"] + net["seed"] + float(x0.sum()))


def _patch_scoring(monkeypatch, calls, grid):
    """Route score to _ModelDataOnly adapters over the (budget, seed) cells grid."""
    monkeypatch.setattr(H, "make_adapter", lambda study: _ModelDataOnly(study, calls))
    monkeypatch.setattr(H, "on_device", lambda md, device: md)      # the batches are not arrays
    monkeypatch.setattr(cohort_runs, "open_cohort", lambda ad, d: {"cells": {f"{b}_{s}": None for b, s in grid}})
    monkeypatch.setattr(cohort_runs, "load_cell", lambda ad, d, dev, budget, seed: {"budget": budget, "seed": seed})


def test_scoring_pairs_each_checkpoint_with_its_own_objective_on_the_heldout_batch(tmp_path, monkeypatch):
    """Two cohorts with distinct objectives are scored on one batch of HELDOUT_SEED each, and every row carries the
    objective of its own budget and training seed."""
    calls = []
    grid = [(0, 0), (0, 1), (5, 0), (5, 1)]
    _patch_scoring(monkeypatch, calls, grid)
    settings = dict(studies=["validation", "lqinventory"], n_paths=7)
    out = H.score(settings, str(tmp_path), str(tmp_path / "ckpt"), "cpu")
    doc = results_io.read_json(out)
    assert calls == [("validation", H.HELDOUT_SEED, 7), ("lqinventory", H.HELDOUT_SEED, 7)]
    assert doc["heldout_seed"] == H.HELDOUT_SEED
    want = [dict(study=st, budget=b, train_seed=s, L_heldout=NET_SCALE[st] * (100 * b + s + H.HELDOUT_SEED))
            for st in settings["studies"] for b, s in grid]
    assert doc["rows"] == want
