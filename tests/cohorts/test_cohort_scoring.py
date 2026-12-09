"""Scoring a small deterministic checkpoint cohort with the adapter _Tiny, whose worked scores are given in its
docstring."""
from pathlib import Path
import os

import numpy as np
import pytest
import torch

from experiments import split_sample_cohorts
from experiments.common import results_io, cohort_runs
from mvfbsdej.methods import split_sample
from tests.helpers import files_under
from experiments.common.rowchecks import check_split_artifact, checkpoint_relpath, effectivity_band

B_A, B_B = 7, 5


class _Tiny:
    """A cohort, and its own evaluation, whose net is one number w = budget + 1 read from its checkpoint. A seed s has the pilot
    initial value s + 1 and the scoring initial value 10 (s + 1), so mixing up a seed or a checkpoint changes a score:

        mX frozen by the pilot = w (s + 1)          candidate Xh = w 10 (s + 1)
        E_X0 = mX, E_YT = Xh, E_CX = 0.5, E_CY = 0.25, E_pi their sum
        D_pi = Xh + 10 (s + 1)
    """
    name = "lqinventory"
    N = 2

    def __init__(self):
        self.calls = {"model": [], "exact": [], "pilot": []}
        self.seen_devices = set()

    @property
    def evaluation(self):
        return self

    def load_net(self, ck, device):
        self.seen_devices.add(device)
        return float(ck["budget"] + 1)

    def _md(self, value, n):
        z = np.zeros((n, 2))
        return split_sample.ModelData(dW=z, dNc=z, x0=np.full(n, float(value)), N=2, tau=0.5, params={})

    def make_model_batch(self, seed, n):
        self.calls["model"].append((seed, n))
        return self._md(seed - 5_000_000 + 1, n)

    def make_batch(self, seed, n):
        self.calls["exact"].append((seed, n))
        s = seed - 9_000_000
        return self._md(10 * (s + 1), n), {"reference": 10.0 * (s + 1)}

    def pilot_stats(self, net, md):
        self.calls["pilot"].append(float(md.x0.mean()))
        return split_sample.FrozenStats(stats={"mX": np.array([net * float(md.x0.mean())])})

    def rollout(self, net, md, fs):
        z = np.zeros((md.x0.shape[0], 1))
        return split_sample.Candidate(z + net * float(md.x0.mean()), z, z, z)

    def score_E(self, cand, fs, md):
        ch = dict(E_X0=float(fs.stats["mX"][0]), E_YT=float(cand.Xh.mean()),
                  E_CX=0.5, E_CY=0.25)
        return dict(ch, E_pi=sum(ch.values()))

    def true_D(self, cand, exact, md):
        return float(cand.Xh.mean()) + exact["reference"]


def _cohort(tmp_path, cells=("1_1", "0_0", "0_1", "1_0")):
    """A tiny adapter, an index listing cells in the given order and the checkpoints they name."""
    ad = _Tiny()
    for key in cells:
        budget, seed = map(int, key.split("_"))
        path = cohort_runs.checkpoint_path(tmp_path, ad.name, budget, seed)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"budget": budget, "train_seed": seed}, path)
    index = {"cells": {k: {"path": checkpoint_relpath(*map(int, k.split("_")))}
                                      for k in cells}}
    return ad, index


def _score(ad, index, tmp_path, B_pilot=B_A, device="cpu"):
    return cohort_runs.score_cohort(ad, index, B_pilot, B_B, str(tmp_path), str(tmp_path), device)["rows"]


def test_interleaved_cells_have_their_worked_scores_with_one_pair_of_batches_per_seed_and_a_pilot_per_checkpoint(
        tmp_path):
    ad, index = _cohort(tmp_path)
    rows = _score(ad, index, tmp_path)
    assert [(r["budget"], r["train_seed"]) for r in rows] == [(1, 1), (0, 0), (0, 1), (1, 0)]
    for r in rows:
        w, s = r["budget"] + 1, r["train_seed"]
        assert r["E_X0"] == w * (s + 1) and r["E_YT"] == w * 10 * (s + 1)
        assert r["E_pi_plugin"] == w * 11 * (s + 1) + 0.75
        assert r["D_pi"] == 10 * (s + 1) * (w + 1)
        assert (r["pilot_seed"], r["score_seed"]) == (5_000_000 + s, 9_000_000 + s)
        assert r["frozen_stats_sup_discrepancy"] == 9 * w * (s + 1) and r["frozen_stats_rel_discrepancy"] == 9
    # The batches of a seed are drawn once and shared by its two checkpoints; the pilot statistics are not.
    assert ad.calls["model"] == [(5_000_001, B_A), (5_000_000, B_A)]
    assert ad.calls["exact"] == [(9_000_001, B_B), (9_000_000, B_B)]
    assert ad.calls["pilot"] == [2.0, 2.0, 1.0, 1.0]
    art = results_io.read_json(str(tmp_path / "lqinventory" / "scores.json"))
    check_split_artifact(art, [0, 1], [0, 1], B_A, B_B, benchmark="lqinventory")        # the real reader accepts it


@pytest.mark.parametrize("scoring_device, used", [(None, "cuda:0"), ("cpu", "cpu")])
def test_an_adapter_is_scored_on_its_scoring_device_and_the_fingerprint_records_it(tmp_path, scoring_device, used):
    ad, index = _cohort(tmp_path, ("0_0",))
    if scoring_device is not None:
        ad.scoring_device = scoring_device
    _score(ad, index, tmp_path, device="cuda:0")
    assert ad.seen_devices == {used}
    assert results_io.read_json(str(tmp_path / "lqinventory" / "scores.json"))[
        "fingerprint"]["device_norm"] == used


class _Unread:
    """A candidate path array whose conversion fails the test."""
    def __array__(self, *args, **kwargs):
        raise AssertionError("an unused candidate statistic was computed")


@pytest.mark.parametrize("pilot", [False, True])
def test_only_the_statistics_the_pilot_froze_are_reduced_from_the_candidate(tmp_path, pilot):
    """Without a pilot neither candidate mean is taken and a pilot batch size is refused; a pilot freezing mX alone
    leaves Yh unread."""
    ad, index = _cohort(tmp_path, ("0_0",))
    z = np.zeros((B_B, 1))
    cand = split_sample.Candidate(z, _Unread(), z, z) if pilot else split_sample.Candidate(_Unread(), _Unread(), z, z)
    ad.rollout = lambda net, md, fs: cand
    ad.score_E = lambda cand, fs, md: dict(E_pi=1.0, E_X0=0.25, E_YT=0.25, E_CX=0.25, E_CY=0.25)
    ad.true_D = lambda cand, exact, md: 1.0
    if not pilot:
        ad.pilot_stats = None
        with pytest.raises(ValueError, match="no pilot"):
            _score(ad, index, tmp_path, B_pilot=B_A)
    rows = _score(ad, index, tmp_path, B_pilot=B_A if pilot else None)
    assert ("frozen_stats_sup_discrepancy" in rows[0]) == pilot


def _previous_artifact(ad, index, tmp_path):
    _score(ad, index, tmp_path)
    path = tmp_path / "lqinventory" / "scores.json"
    return path, path.read_bytes()


def test_band_takes_every_defined_ratio():
    """A tiny positive pair still reaches the band and D_pi = 0 gives a zero ratio."""
    rows = [dict(budget=b, train_seed=0, E_pi_plugin=e, D_pi=d) for b, (e, d) in enumerate(((1.0, 0.5), (5e-15, 5e-14)))]
    assert effectivity_band(rows, "cohort") == (0.5, 10.0)
    assert effectivity_band(rows + [dict(budget=9, train_seed=1, E_pi_plugin=2.0, D_pi=0.0)], "cohort") == (0.0, 10.0)


def test_a_zero_estimator_is_scored_but_has_no_band_and_leaves_the_cohort_artifact_as_it_was(tmp_path, monkeypatch):
    """The cohort scorer records E_pi_plugin = 0; split_sample_cohorts.score, which reports D_pi / E_pi_plugin, names the
    cell with no ratio and leaves the previous artifact byte-identical."""
    ad, index = _cohort(tmp_path, ("0_0",))
    monkeypatch.setattr(split_sample_cohorts, "make_adapter", lambda bench: ad)
    monkeypatch.setattr(split_sample_cohorts.cohort_runs, "read_index", lambda adapter, seeds, budgets, d: index)
    settings = {"lqinventory": {"seeds": [0], "budgets": [0], "B_A": B_A, "B_B": B_B}}
    path, = split_sample_cohorts.score(settings, str(tmp_path), str(tmp_path), "cpu")
    first = Path(path).read_bytes()
    ad.score_E = lambda cand, fs, md: dict(E_pi=0.0, E_X0=0.0, E_YT=0.0, E_CX=0.0, E_CY=0.0)
    with pytest.raises(ValueError, match=r"E_pi_plugin = 0 at \(budget, seed\) \[\(0, 0\)\]"):
        split_sample_cohorts.score(settings, str(tmp_path), str(tmp_path), "cpu")
    assert Path(path).read_bytes() == first
    assert _score(ad, index, tmp_path)[0]["E_pi_plugin"] == 0.0


@pytest.mark.parametrize("channels, match", [
    (dict(E_pi=-1e-13, E_X0=0.0, E_YT=0.0, E_CX=0.0, E_CY=0.0), "lqinventory score at 0_0: E_pi=-1e-13 not finite"),
    # The channels sum to E_pi = 5, but one is negative.
    (dict(E_pi=5.0, E_X0=0.0, E_YT=5.0, E_CX=-1.0, E_CY=1.0), "lqinventory score at 0_0: E_CX=-1.0 not finite"),
])
def test_a_negative_score_fails_before_it_replaces_a_valid_artifact(tmp_path, channels, match):
    ad, index = _cohort(tmp_path, ("0_0",))
    path, first = _previous_artifact(ad, index, tmp_path)
    ad.score_E = lambda cand, fs, md: channels
    with pytest.raises(ValueError, match=match):
        _score(ad, index, tmp_path)
    assert path.read_bytes() == first


@pytest.mark.parametrize("sizes, count", [((800, 100), 8), ((100, 100), 1), ((250, 100), None), ((0, 100), None),
                                          ((100, 0), None)])
def test_a_chunk_size_must_divide_a_positive_total(sizes, count):
    settings = {"B": sizes[0], "C": sizes[1]}
    if count is not None:
        assert cohort_runs.chunk_count(settings, "B", "C") == count
        return
    with pytest.raises(ValueError, match=f"B={sizes[0]}.*C={sizes[1]}"):
        cohort_runs.chunk_count(settings, "B", "C")


def test_a_score_that_finds_a_checkpoint_missing_in_the_second_cohort_leaves_the_first_output_as_it_was(tmp_path):
    settings = {"validation": {"seeds": [0], "budgets": [0], "B_A": 8, "B_B": 8},
                "lqinventory": {"seeds": [0], "budgets": [0], "B_A": 8, "B_B": 8}}
    ck, out = tmp_path / "ck", tmp_path / "out"
    split_sample_cohorts.train(settings, str(ck), "cpu")
    first = out / "linear" / "neural" / "scores.json"
    first.parent.mkdir(parents=True)
    first.write_bytes(b"known good bytes")
    os.remove(cohort_runs.checkpoint_path(ck, "lqinventory", 0, 0))
    with pytest.raises(FileNotFoundError, match="checkpoint missing at 0_0"):
        split_sample_cohorts.score(settings, str(out), str(ck), "cpu")
    assert first.read_bytes() == b"known good bytes"
    assert files_under(out) == ["linear/neural/scores.json"]
