"""The candidate-statistics study: the accumulator on worked chunks, the batches one checkpoint is scored on, the
choice of chunks of batch C, and refusal of unusable rows before anything is published."""
import os
from pathlib import Path
import types

import numpy as np
import pytest

from experiments.solver_comparisons import candidate_stats_effectivity as cse
from mvfbsdej.methods import split_sample
from experiments.common import results_io
from tests.helpers import files_under
from experiments.common.seeds import candidate_chunk_seed, pilot_seed, score_seed


def _cand(Xh):
    return types.SimpleNamespace(Xh=np.asarray(Xh, float))


def _fold(pilot_stats, *cands):
    acc = {"sum": {}, "m2": {}, "n": 0}
    for c in cands:
        cse.accumulate(pilot_stats, c, acc)
    return cse.stats_from_accumulator(pilot_stats, acc)


def test_unequal_chunks_pool_to_the_mean_standard_error_and_gap_of_all_paths():
    """Six paths at two nodes arrive in chunks of two and four. Node 0 holds 1, 3, 5, 7, 9, 11 (mean 6, variance 14)
    and node 1 holds five zeros and a 6 (mean 1, variance 6); the pilot means 2 and -1 lie 4 and 2 below them."""
    first = _cand([[1, 0], [3, 0]])
    second = _cand([[5, 0], [7, 0], [9, 0], [11, 6]])
    own, se, gap, per_stat = _fold(split_sample.FrozenStats(stats={"mX": np.array([2.0, -1.0])}), first, second)
    assert own.stats["mX"] == pytest.approx([6.0, 1.0], rel=1e-14)
    assert se["mX"] == pytest.approx(np.sqrt(14 / 6), rel=1e-14)
    assert gap == pytest.approx(4.0, rel=1e-14) and per_stat["mX"] == pytest.approx(4.0, rel=1e-14)


def test_a_large_offset_leaves_the_standard_error_whatever_the_chunking():
    """1,000 values alternating 1e8 - 1 and 1e8 + 1 have standard error std(ddof=1) / sqrt(1000) = 0.0316386 in one
    chunk, in ten, and in uneven chunks; a constant sample has exactly zero."""
    x = 1e8 + np.resize([-1.0, 1.0], 1000)
    pilot = split_sample.FrozenStats(stats={"mX": np.array([0.0])})
    expected = x.std(ddof=1) / np.sqrt(1000)
    assert expected == pytest.approx(0.0316386, rel=1e-6)
    for cuts in ([1000], [100] * 10, [1, 249, 250, 500]):
        parts = np.split(x, np.cumsum(cuts)[:-1])
        _, se, _, _ = _fold(pilot, *[_cand(part[:, None]) for part in parts])
        assert se["mX"] == pytest.approx(expected, rel=1e-9)
    _, se, _, _ = _fold(pilot, _cand(np.full((500, 1), 1e8)), _cand(np.full((500, 1), 1e8)))
    assert se["mX"] == 0.0


def test_candidate_shape_that_would_broadcast_against_the_pilot_is_refused():
    """A candidate statistic of shape (1,) would broadcast against a pilot statistic of shape (4,)."""
    with pytest.raises(ValueError, match="Statistic 'mX': candidate shape"):
        _fold(split_sample.FrozenStats(stats={"mX": np.zeros(4)}), _cand(np.zeros((8, 1))))


def test_unregistered_statistic_is_refused():
    with pytest.raises(KeyError, match="No candidate component is registered for statistic 'mZ'"):
        _fold(split_sample.FrozenStats(stats={"mZ": np.zeros(3)}), _cand(np.zeros((16, 3))))


class _Adapter:
    """A one-dimensional stand-in whose batches, pilot statistic and scores are fixed by the seeds they are built from.
    A batch is its seed; the pilot statistic is the seed of the batch it is estimated on; a candidate is the seed of its
    batch minus the statistic driving it; a candidate scores the squared distance of its mean from the statistic it is
    scored under, or zero under the candidate's own statistics when zero_own is set."""
    name = "validation"

    def __init__(self, zero_own=False):
        self.zero_own, self.pilot, self.scored = zero_own, None, []

    @property
    def evaluation(self):
        return self

    def make_model_batch(self, seed, n):
        return types.SimpleNamespace(seed=seed, n=n)

    def pilot_stats(self, net, md):
        self.pilot = split_sample.FrozenStats(stats={"mX": np.array([float(md.seed)])})
        return self.pilot

    def rollout(self, net, md, fs):
        return _cand(np.full((md.n, 1), md.seed - fs.stats["mX"][0]))

    def score_E(self, cand, fs, md):
        own = fs is not self.pilot
        self.scored.append((cand, own))
        e = 0.0 if own and self.zero_own else float((cand.Xh.mean() - fs.stats["mX"][0]) ** 2)
        return {"E_pi": e, **{c: e / 4 for c in cse.CHANNELS}}


SETTINGS = dict(benchmarks=["validation"], B_A=3, B_B=2, B_C=6, C_CHUNK=3)


def _score(monkeypatch, results_dir, adapter):
    monkeypatch.setattr(cse, "open_study", lambda bench, ck: (adapter, {"cells": {"0_0": {}}}))
    monkeypatch.setattr(cse.cohort_runs, "load_cell", lambda *a, **k: object())
    return cse.score(SETTINGS, results_dir, os.path.join(results_dir, "no-checkpoints"), "cpu")


def test_one_checkpoint_is_scored_under_the_pilot_and_its_own_statistics_on_the_same_candidate(tmp_path, monkeypatch):
    """The pilot statistic comes from batch A. Batch C is rolled out under it, and its candidate mean, with the pilot
    removed, is the own statistic. The candidate of batch B is scored under the pilot and under the own statistic."""
    s_A, s_B = pilot_seed(0), score_seed(0)
    s_C = [candidate_chunk_seed(0, k) for k in range(2)]
    adapter = _Adapter()
    (row,) = results_io.read_json(_score(monkeypatch, str(tmp_path), adapter))["rows"]
    assert row["E_pi_plug"] == pytest.approx((s_B - 2 * s_A) ** 2, rel=1e-12)
    assert row["E_pi_cand"] == pytest.approx((s_B - np.mean(s_C)) ** 2, rel=1e-12)
    (plug_cand, plug_own), (own_cand, own_own) = adapter.scored
    assert (plug_own, own_own) == (False, True) and plug_cand is own_cand


def test_chunks_of_batch_c_that_reach_the_scoring_batch_are_refused_before_a_checkpoint_is_loaded(monkeypatch,
                                                                                                   tmp_path):
    """25 chunks of 32,000 paths put chunk 20 of training seed 3 on its scoring batch B."""

    class Untouchable:
        name = "validation"

        def __getattr__(self, attr):
            pytest.fail(f"adapter.{attr} used before the stream check")

    monkeypatch.setattr(cse, "open_study", lambda bench, ck: (Untouchable(), {"cells": {"0_3": {}}}))
    monkeypatch.setattr(cse.cohort_runs, "load_cell",
                        lambda *a, **k: pytest.fail("checkpoint loaded before the stream check"))
    with pytest.raises(ValueError, match="chunk 20 of batch C"):
        cse.score(dict(cse.PAPER, C_CHUNK=32_000, benchmarks=["validation"]), str(tmp_path / "results"),
                  str(tmp_path / "checkpoints"), "cpu")
    assert files_under(tmp_path) == []


def test_effectivity_change_refuses_negated_squared_scores():
    """Both scores negative leave their ratio looking valid."""
    row = dict(benchmark="validation", budget=0, train_seed=0, E_pi_plug=-3.0, E_pi_cand=-2.0)
    with pytest.raises(ValueError, match=r"row \('validation', 0, 0\): E_pi_plug=-3.0, E_pi_cand=-2.0 not finite"):
        cse.effectivity_change(row)


def test_a_zero_candidate_score_leaves_the_previous_result_and_a_fresh_directory_empty(tmp_path, monkeypatch):
    """The score raises for the zero own-statistic score before publishing: a valid file keeps its bytes and an empty
    directory stays empty."""
    path = _score(monkeypatch, str(tmp_path), _Adapter())
    before = Path(path).read_bytes()
    with pytest.raises(ValueError, match=r"row \('validation', 0, 0\): E_pi_cand=0.0 is not positive"):
        _score(monkeypatch, str(tmp_path), _Adapter(zero_own=True))
    assert Path(path).read_bytes() == before
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    with pytest.raises(ValueError, match="E_pi_cand=0.0 is not positive"):
        _score(monkeypatch, str(fresh), _Adapter(zero_own=True))
    assert files_under(fresh) == []


def _change_rows(study, changes):
    """Rows of one study whose effectivity change is each of changes: E_plug / E_cand - 1 with E_cand = 1."""
    return [dict(benchmark=study, budget=0, train_seed=i, E_pi_plug=1.0 + c, E_pi_cand=1.0,
                 cand=dict(E_CX=0.5)) for i, c in enumerate(changes)]


def test_the_summary_reports_median_95th_percentile_and_maximum_of_the_effectivity_change_per_study(capsys):
    """Five changes 0.01, 0.02, 0.04, 0.08, 0.20 have median 0.04, 95th percentile 0.08 + 0.8 (0.20 - 0.08) = 0.176 and
    maximum 0.20; the second study is summarised on its own rows."""
    rows = _change_rows("A", [0.20, 0.01, 0.08, 0.02, 0.04]) + _change_rows("B", [0.5])
    stats = cse.effectivity_statistics(rows)
    assert stats["A"] == pytest.approx(dict(n=5, median=0.04, p95=0.176, max=0.20), rel=1e-12)
    assert stats["B"] == dict(n=1, median=0.5, p95=0.5, max=0.5)
    cse.summarise(dict(rows=rows))
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("A "))
    assert line.split()[:5] == ["A", "5", "4.0000", "17.6000", "20.0000"]


def test_the_saved_rows_give_the_table_statistics_of_each_study():
    """Median, 95th percentile and maximum of the saved effectivity change, in percent, match the appendix table after
    two-significant-figure rounding (maximum rounded up)."""
    art = results_io.read_json(os.path.join("results", cse.RESULT))
    stats = cse.effectivity_statistics(art["rows"])
    want = {"validation": (90, 0.0205, 2.5508, 4.8529),
            "nonlinear_mean_0": (30, 0.2227, 1.9129, 2.9099),
            "nonlinear_mean_1": (30, 0.3119, 9.9748, 11.7363),
            "lsmc": (100, 0.0032, 0.0549, 0.0641),
            "lqinventory": (90, 0.0360, 3.9313, 8.6455)}
    assert set(stats) == set(want)
    for name, (n, med, p95, mx) in want.items():
        st = stats[name]
        assert st["n"] == n
        assert (100 * st["median"], 100 * st["p95"], 100 * st["max"]) == pytest.approx((med, p95, mx), abs=5e-5)
