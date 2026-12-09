"""Checkpoint selection on small prescribed inputs: the streaming held-out error, the selection and test draws behind
each score, the within-seed ranking rule and the refusal of unusable saved rows."""
from pathlib import Path
import types

import numpy as np
import pytest

from experiments.solver_comparisons import checkpoint_selection as CS

TAG = {"A": 1, "S": 2}


def _chunk(X, Y, Z, U):
    return types.SimpleNamespace(Xh=np.array(X, dtype=float), Yh=np.array(Y, dtype=float),
                                 Zh=np.array(Z, dtype=float), Uh=np.array(U, dtype=float))


def test_streaming_error_over_unequal_chunks_with_worst_nodes_apart():
    """Three paths, two steps, zero references, split 1+2: the node means of squared X are (0, 4/3, 8/3), so the maximum
    falls at a different node in each chunk and D = 8/3 + 1 + tau * 2 * 1 + tau * nu * 2 * 4 = 32/3. Taking the
    maximum within each chunk would give 4 for the X term."""
    N, tau, nu = 2, 0.5, 1.5
    X = [[0, 2, 0], [0, 0, 2], [0, 0, 2]]
    zero = dict(X=np.zeros((3, N + 1)), Y=np.zeros((3, N + 1)), Z=np.zeros(N), U=np.zeros(N))
    acc = CS.DAccumulator(N)
    for part in (slice(0, 1), slice(1, 3)):
        n = len(X[part])
        acc.add(_chunk(X[part], np.ones((n, N + 1)), np.ones((n, N)), 2 * np.ones((n, N))),
                dict(zero, X=zero["X"][part], Y=zero["Y"][part]))
    assert acc.n == 3
    assert acc.value(tau, nu) == pytest.approx(32 / 3, rel=1e-14)


class _TaggedAdapter:
    """An adapter whose batches carry the stream they were drawn for (1 pilot, 2 selection) and whose scores
    read it: E_plug_S = 10 * budget + 1000 * tag, L_S = 100 * budget + 1000 * tag, and a test chunk puts a constant
    error budget + 1 on X, so D_T = (budget + 1) ** 2."""

    name, N, tau, p = "validation", 2, 0.5, {"nu1": 1.5}

    def __init__(self, calls):
        self.calls = calls

    @property
    def evaluation(self):
        return self

    def make_model_batch(self, seed, n):
        kind = "S" if seed == CS.selection_seed(3) else "A"
        self.calls["model"].append((kind, n))
        return types.SimpleNamespace(kind=kind, n=n, x0=TAG[kind], dW=None, dNc=None)

    def make_batch(self, seed, n):
        self.calls["test"].append(seed)
        exact = dict(X=np.zeros((n, 3)), Y=np.zeros((n, 3)), Z=np.zeros(2), U=np.zeros(2))
        return types.SimpleNamespace(kind="T", n=n), exact

    def pilot_stats(self, net, md_A):
        return md_A

    def rollout(self, net, md, stats):
        assert stats.kind == "A"
        self.calls["rollout"].append((net["budget"], md.kind, id(md)))
        X = np.full((md.n, 3), float(net["budget"] + 1))
        return types.SimpleNamespace(Xh=X, Yh=0 * X, Zh=0 * X[:, :2], Uh=0 * X[:, :2], net=net)

    def score_E(self, cand, stats, md):
        return dict(E_pi=10.0 * cand.net["budget"] + 1000 * TAG[md.kind])

    def training_loss(self, net, p, N, tau, x0, dW, dNc):
        return 100.0 * net["budget"] + 1000 * x0

    def true_D(self, cand, exact, md):
        return float(cand.net["budget"] + 1) ** 2


class _ExactAtBudgetZero(_TaggedAdapter):
    """A _TaggedAdapter whose budget-0 checkpoint reproduces the test cohort exactly, so its D_T is 0."""

    def rollout(self, net, md, stats):
        cand = super().rollout(net, md, stats)
        cand.Xh = cand.Xh * (net["budget"] != 0)
        return cand

    def true_D(self, cand, exact, md):
        return float(cand.Xh[0, 0]) ** 2


def _score_seed_3(tmp_path, monkeypatch, adapter):
    """CS.score of the checkpoints of budgets 0 and 5 of seed 3, from adapter, into tmp_path."""
    monkeypatch.setattr(CS, "make_adapter", lambda study: adapter)
    monkeypatch.setattr(CS, "on_device", lambda md, device: md)      # the tagged batches are not arrays
    monkeypatch.setattr(CS.cohort_runs, "open_cohort", lambda ad, d: {"_config": dict(seeds=[3], budgets=[0, 5])})
    monkeypatch.setattr(CS.cohort_runs, "load_cell", lambda ad, d, dev, budget, seed: dict(budget=budget))
    settings = dict(studies=["validation"], seeds=[3], B_A=4, B_S=2, B_T=6, T_CHUNK=3)
    return CS.score(settings, str(tmp_path), str(tmp_path), "cpu")


def test_score_gives_both_checkpoints_of_a_seed_the_same_selection_draws_and_a_distinct_test_batch(
        tmp_path, monkeypatch):
    """Two checkpoints of seed 3: one pilot batch and one selection batch, both rolled out by each checkpoint, then
    two test chunks, none on the selection seed. The rows carry the selection-batch scores and the test errors."""
    calls = dict(model=[], test=[], rollout=[])
    out = _score_seed_3(tmp_path, monkeypatch, _TaggedAdapter(calls))
    assert calls["model"] == [("A", 4), ("S", 2)]
    assert calls["test"] == [CS.cohort_seed(3, 0), CS.cohort_seed(3, 1)]
    assert CS.selection_seed(3) not in calls["test"]
    selection = [(b, i) for b, kind, i in calls["rollout"] if kind == "S"]
    assert [b for b, i in selection] == [0, 5] and selection[0][1] == selection[1][1]
    rows = CS.results_io.read_json(out)["rows"]
    assert rows == [dict(study="validation", budget=0, train_seed=3, E_plug_S=2000.0, L_S=2000.0, D_T=1.0),
                    dict(study="validation", budget=5, train_seed=3, E_plug_S=2050.0, L_S=2500.0, D_T=36.0)]


def test_summary_of_a_hand_ranked_cohort_with_ties():
    """Two seeds over four budgets with ties in D_T and L_S: the best checkpoint and each selection are the
    lowest-budget minimisers, R = D_T(pick) / D_T(best), and the final checkpoint and each selection hit on an equal
    D_T, so in seed 0 E hits by picking budget 50, tied in D_T with the best budget 25. Each seed is ranked on its own scores: summed over the seeds E and L would both
    pick budget 25, and ranking on D_T would pick budget 25 for E in seed 0."""
    budgets = (0, 25, 50, 100)
    table = {0: dict(D_T=(4, 1, 1, 2), E_plug_S=(3, 2, 1, 5), L_S=(1, 1, 9, 9)),
             1: dict(D_T=(2, 3, 1, 1), E_plug_S=(5, 1, 4, 3), L_S=(4, 3, 1, 2))}
    rows = [dict(study="s", train_seed=seed, budget=b, **{k: float(v[j]) for k, v in cols.items()})
            for seed, cols in table.items() for j, b in enumerate(budgets)]
    s = CS.summary(rows[::-1])["s"]
    assert s["per_seed"] == [
        dict(train_seed=0, best_budget=25, R_Final=2.0, Final_hit=False, E_budget=50, R_E=1.0, E_hit=True,
             L_budget=0, R_L=4.0, L_hit=False),
        dict(train_seed=1, best_budget=50, R_Final=1.0, Final_hit=True, E_budget=25, R_E=3.0, E_hit=False,
             L_budget=50, R_L=1.0, L_hit=True)]
    assert s["Final"] == dict(worst=2.0, hits=1, seeds=2)
    assert s["E"] == dict(median=2.0, worst=3.0, hits=1, seeds=2)
    assert s["L"] == dict(median=2.5, worst=4.0, hits=1, seeds=2)


def _selection_rows(cells=3):
    rows = [dict(study="validation", budget=b, train_seed=0, E_plug_S=e, L_S=1.0, D_T=d)
            for b, e, d in ((0, 3.0, 4.0), (25, 1.0, 1.0), (50, 2.0, 2.0))][:cells]
    return dict(studies=["validation"], seeds=[0]), {"validation": [r["budget"] for r in rows]}, rows


def test_selection_refuses_a_negative_estimator_score_that_would_win():
    config, budgets, rows = _selection_rows()
    CS._check_cells(rows, config, budgets)
    assert CS.summary(rows)["validation"]["per_seed"][0]["E_budget"] == 25
    rows[0]["E_plug_S"] = -1.0
    assert CS.summary(rows)["validation"]["per_seed"][0]["E_budget"] == 0
    with pytest.raises(ValueError, match=r"budget 0 seed 0: E_plug_S=-1.0 not finite and nonnegative"):
        CS._check_cells(rows, config, budgets)


@pytest.mark.parametrize("field", ["E_plug_S", "D_T"])
def test_selection_refuses_a_null_required_score(field):
    """On an otherwise valid one-cell cohort, a null estimator score or test error names its field and cell."""
    config, budgets, rows = _selection_rows(cells=1)
    CS._check_cells(rows, config, budgets)
    rows[0][field] = None
    with pytest.raises(ValueError, match=rf"validation budget 0 seed 0: {field}=None not finite and nonnegative"):
        CS._check_cells(rows, config, budgets)


def test_selection_accepts_a_study_without_a_held_out_loss():
    config, budgets, rows = _selection_rows(cells=1)
    rows[0]["L_S"] = None
    CS._check_cells(rows, config, budgets)


def test_selection_refuses_a_held_out_loss_in_some_rows_only():
    config, budgets, rows = _selection_rows()
    rows[0]["L_S"] = None
    with pytest.raises(ValueError, match="held-out loss L_S in some rows only"):
        CS._check_cells(rows, config, budgets)


def test_a_zero_best_test_error_names_the_study_and_seed_and_leaves_the_saved_selection_as_it_was(
        tmp_path, monkeypatch, capsys):
    """The zero test error passes the row checks, but the test-error ratios then have no denominator: the score
    raises before it writes, and the previous checkpoint_selection.json is byte-identical."""
    out = _score_seed_3(tmp_path, monkeypatch, _TaggedAdapter(dict(model=[], test=[], rollout=[])))
    first = Path(out).read_bytes()
    capsys.readouterr()
    with pytest.raises(ValueError, match="validation seed 3: the best test error D_T is 0"):
        _score_seed_3(tmp_path, monkeypatch, _ExactAtBudgetZero(dict(model=[], test=[], rollout=[])))
    assert Path(out).read_bytes() == first
    assert "wrote" not in capsys.readouterr().out
