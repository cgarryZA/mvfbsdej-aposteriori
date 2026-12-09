"""The inventory-control study on miniature local inputs: the scoring artifact must belong to the checkpoints, rechecks
take distinct checkpoints, and refinement and recheck ensembles follow the budget rather than its position in the
request."""
import json

import pytest

from experiments.lqinventory import control
from tests.helpers import files_under


class _Started(Exception):
    """Raised in place of the first checkpoint load: the input boundary has been passed."""


def _inventory_inputs(tmp_path):
    """A one-seed, two-budget checkpoint index whose files exist, and a valid scoring artifact at B_A = 20, B_B = 10
    holding its rows in reverse order."""
    ck, out = tmp_path / "ck", tmp_path / "out"
    pack = ck / "lqinventory"
    (pack / "ckpt").mkdir(parents=True)
    (out / "lqinventory").mkdir(parents=True)
    ckpt = lambda b: f"ckpt/{b}_0.pt"
    for b in (0, 25):
        (pack / "ckpt" / f"{b}_0.pt").write_bytes(b"")
    (pack / "checkpoints.json").write_text(json.dumps(dict(
        _config=dict(seeds=[0], budgets=[0, 25]), cells={f"{b}_0": dict(path=ckpt(b)) for b in (0, 25)})), encoding="utf-8")
    rows = [dict(budget=b, train_seed=0, ckpt=ckpt(b), E_pi_plugin=1.0, D_pi=2.0, E_X0=0.0, E_YT=0.25, E_CX=0.25,
                 E_CY=0.5) for b in (25, 0)]
    return ck, out, dict(benchmark="lqinventory", B_A=20, B_B=10, rows=rows)


@pytest.mark.parametrize("change, match", [
    (lambda a: a.update(B_B=11), r"\(B_A, B_B\) = \(20, 11\) != \(20, 10\)"),
    (lambda a: a["rows"][1].update(budget=False), "row 1 has budget=False, not a nonnegative integer"),
    (lambda a: a["rows"][0].update(E_pi_plugin=-1.0), r"cell \(budget 25, seed 0\): E_pi_plugin=-1.0 not finite"),
    (lambda a: a["rows"][0].update(ckpt="ckpt/999_0.pt"),
     r"not scored on the lqinventory checkpoint of their own cell \(cells \['25_0'\]\)"),
])
def test_a_malformed_scoring_artifact_is_refused_before_any_checkpoint_is_loaded(tmp_path, monkeypatch, change, match):
    """The valid artifact passes the input boundary and reaches the first checkpoint load; one at another scoring
    batch size, with a False budget, a negative estimator or a row scored on another checkpoint is refused before it,
    with nothing written."""
    def started(*args, **kwargs):
        raise _Started
    monkeypatch.setattr(control.cohort_runs, "load_cell", started)
    s = dict(control.PAPER, seeds=[0], budgets=[0, 25], late=25, B_A=20, B_B=10)
    ck, out, art = _inventory_inputs(tmp_path)
    path = out / "lqinventory" / "scores.json"
    path.write_text(json.dumps(art), encoding="utf-8")
    with pytest.raises(_Started):
        control.score(s, out, ck, "cpu")
    change(art)
    path.write_text(json.dumps(art), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        control.score(s, out, ck, "cpu")
    assert files_under(out) == ["lqinventory/scores.json"]


def test_identity_recheck_takes_distinct_checkpoints_whose_largest_scores_share_a_checkpoint(monkeypatch):
    """The two largest |z| (10 and 9) belong to checkpoint (0, 0) in cohorts A and B: three rechecks go to (0, 0) in
    cohort A, (25, 0) in cohort A and (50, 1) in cohort B, each on three ensembles with streams of its own."""
    cell = lambda b, seed, zA, zB: {"budget": b, "train_seed": seed, **{
        k: {"identity_paired_minus_sq": z, "identity_paired_minus_sq_se": 1.0} for k, z in (("A", zA), ("B", zB))}}
    cells = [cell(0, 0, 10, 9), cell(25, 0, 8, 7), cell(50, 1, 1, 2)]
    evaluated = []
    monkeypatch.setattr(control, "ensemble_record", lambda p, N, tau, field, npart, q, rc:
                        evaluated.append(q) or {"regret_paired": 1.0 + 1e-3 * (q % 7), "regret_sq": 1.0})
    s = {"budgets": [0, 25, 50], "identity_recheck": 3, "identity_recheck_ensembles": 3, "npart": 4}
    rows = control.identity_recheck(s, cells, {}, 4, 0.25, lambda b, seed: (b, seed), "cpu", None)
    assert [(r["budget"], r["train_seed"], r["cohort"]) for r in rows] == [(0, 0, "A"), (25, 0, "A"), (50, 1, "B")]
    assert len(evaluated) == len(set(evaluated)) == 9


def test_refinement_and_recheck_seeds_follow_the_budget_not_its_position_in_the_request():
    """Each budget keeps its slot in the paper's budget list whatever budgets a run requests and in whatever order:
    checkpoint (3200, seed 2) refines from 62_020_800 and rechecks from 64_020_800 in every request."""
    published = control.PAPER["budgets"]
    for budgets in (published, published[::-1], [3200, 0, 400]):
        s = dict(control.PAPER, budgets=budgets)
        control.check_streams(s)
        for b in budgets:
            for seed in control.PAPER["seeds"]:
                assert control.refine_seeds(s, seed, b) == control.refine_seeds(control.PAPER, seed, b)
                assert control.recheck_seeds(s, seed, b) == control.recheck_seeds(control.PAPER, seed, b)
        assert control.refine_seeds(s, 2, 3200)[0] == 62_020_800 and control.recheck_seeds(s, 2, 3200)[0] == 64_020_800
    with pytest.raises(ValueError, match="not in the inventory budget list"):
        control.refine_seeds(control.PAPER, 0, 300)


def test_a_late_checkpoint_outside_the_budgets_is_refused_before_any_checkpoint_is_loaded(tmp_path):
    """The frozen-pilot comparison scores the late checkpoint of every seed; a late budget that was never trained
    would fail only after every other evaluation had run, so it is refused first."""
    s = dict(control.PAPER, seeds=[0], budgets=[0, 25], late=3200)
    with pytest.raises(ValueError, match=r"late checkpoint 3200 is not one of the budgets \[0, 25\]"):
        control.score(s, str(tmp_path), str(tmp_path), "cpu")


def test_a_failed_regret_bound_names_the_worst_evaluation_with_its_regret_and_bound():
    """For C = 1, E = 1 and B = 1 the bound is (sqrt(C E) + sqrt(B))^2 = 4. Regret 5 at (budget 0, seed 0, cohort A) and
    6 at (25, 1, B) both exceed it, and the smaller bound / regret is the second; evaluations within the bound are not
    reported, and none is reported when every regret is within it."""
    summary = lambda regret: dict(E=1.0, regret=regret)
    cells = [dict(budget=0, train_seed=0, A=summary(5.0), B=summary(1.0)),
             dict(budget=25, train_seed=1, A=summary(2.0), B=summary(6.0))]
    consts = dict(C_inv=1.0)
    assert control.worst_bound_violation(cells, 1.0, consts) == dict(budget=25, train_seed=1, cohort="B", regret=6.0, bound=4.0)
    cells[1]["B"] = summary(3.0)
    assert control.worst_bound_violation(cells, 1.0, consts)["budget"] == 0
    cells[0]["A"] = summary(4.0)
    assert control.worst_bound_violation(cells, 1.0, consts) is None


def test_the_population_mean_path_reads_only_Y_and_equals_the_first_output_of_the_three_output_field():
    """net_value never converts Z or U (a net whose other outputs are not arrays still serves it), and on the shipped
    budget-3200, seed-2 network its two mean paths over 320 particles equal those of the three-output evaluator."""
    import numpy as np
    import torch
    from pathlib import Path
    from experiments.common import cohort_runs
    from experiments.common.cohorts import make_adapter

    class _OnlyY:
        def __call__(self, t, x):
            return x * 2.0, None, None

    value = control.net_value(_OnlyY(), 4, "cpu")
    assert np.array_equal(value(1, np.array([1.0, -2.0])), [2.0, -4.0])

    adapter = make_adapter("lqinventory")
    root = Path(__file__).resolve().parents[2] / "results"
    net = cohort_runs.load_cell(adapter, root, "cpu", budget=3200, seed=2)
    p, N = adapter.p, adapter.N
    tau = p["T"] / N
    field = control.net_field(net, N, "cpu")
    old = control.mean_paths(p, N, tau, lambda i, x: field(i, x)[0], 320, 7)
    new = control.mean_paths(p, N, tau, control.net_value(net, N, "cpu"), 320, 7)
    for a, b in zip(old, new):
        assert a.dtype == b.dtype and np.array_equal(a, b)
