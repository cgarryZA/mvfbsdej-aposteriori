"""The state-nonlinear study on a reduced setting: its reference tables, the joining of scored rows to study cells and
its training step."""
import json
import shutil

import pytest
import torch

from experiments.state_nonlinear import study as S
from experiments.common import results_io
from experiments.common.rowchecks import checkpoint_relpath
from tests.helpers import files_under

# The production tail tolerance differs from the published one, which the ladder levels that omit it still take.
COARSE = dict(N=10, batch=32,
              reference={"dx": 0.1, "L": 10.0, "Q": 16, "tail_tol": 1e-13, "root_tol": 1e-12},
              finer={"dx": 0.05, "L": 10.0, "Q": 16, "tail_tol": 1e-16, "root_tol": 1e-13},
              ladder={"dx": [{"dx": 0.2, "L": 10.0, "Q": 16}, {"dx": 0.1, "L": 10.0, "Q": 16}]},
              validation_paths=500, projection_tol=1e-4)
# Three budgets listed out of numerical order: the initial, penultimate and final ones are 0, 2 and 4.
SHUFFLED = dict(S.PAPER, **COARSE, seeds=[0, 1], budgets=[4, 0, 2])


@pytest.fixture(scope="module")
def reference_tree(tmp_path_factory):
    """The reference tables and validation record of the reduced settings, built once."""
    results = tmp_path_factory.mktemp("reference") / "results"
    S.compute(SHUFFLED, results)
    return results


@pytest.mark.slow
def test_ladder_levels_that_omit_the_tail_tolerance_take_the_published_one_not_the_production_one(reference_tree):
    """Ladder levels that omit tail_tol record the published 1e-14 while production records the caller's 1e-13."""
    val = results_io.read_json(reference_tree / S.VALIDATION)
    assert val["production"]["tail_tol"] == 1e-13
    assert [row["config"]["tail_tol"] for row in val["ladder"]["dx"]] == [1e-14, 1e-14]


def test_rows_are_joined_by_cell_in_any_order_and_a_missing_study_cell_is_refused():
    cfg = dict(N=40, B_B=1000, seeds=[1, 0], budgets=[5, 0])
    cells = [(s, b) for s in cfg["seeds"] for b in cfg["budgets"]]
    study = dict(_config=cfg, rows=[dict(train_seed=s, budget=b, L_consistency=10 * s + b) for s, b in cells])
    art = dict(benchmark="state_nonlinear", B_A=None, B_B=1000, N=40,
               rows=[dict(train_seed=s, budget=b, ckpt=checkpoint_relpath(b, s), E_pi_plugin=100 * s + b + 0.25,
                          E_X0=100 * s + b + 0.25, E_YT=0.0, E_CX=0.0, E_CY=0.0, D_pi=7 * s + 3 * b + 0.5)
                     for s, b in cells])
    study["rows"].reverse()
    art["rows"] = art["rows"][1:] + art["rows"][:1]
    joined = S.join_rows(study, art)
    assert [(r["train_seed"], r["budget"]) for r in joined] == [(0, 0), (0, 5), (1, 0), (1, 5)]
    assert [(r["L_consistency"], r["E_pi_plugin"], r["D_pi"]) for r in joined] == [
        (0, 0.25, 0.5), (5, 5.25, 15.5), (10, 100.25, 7.5), (15, 105.25, 22.5)]
    for side, row, change in ((study, 2, dict(budget=False)), (art, 0, dict(train_seed=False)), (art, 3, dict(budget=0.0))):
        alias = dict(side["rows"][row], **change)
        with pytest.raises(ValueError, match=r"not a nonnegative integer"):
            S.join_rows(*[dict(x, rows=x["rows"][:row] + [alias] + x["rows"][row + 1:]) if x is side else x
                          for x in (study, art)])
    for header, match in ((dict(benchmark="nonlinear_mean_0", B_A=800000), "records benchmark 'nonlinear_mean_0'"),
                          (dict(B_A=800000), r"\(B_A, B_B\) = \(800000, 1000\)"),
                          (dict(N=41), r"\(N=41\) is not the study's \(N=40\)")):
        with pytest.raises(ValueError, match=match):
            S.join_rows(study, dict(art, **header))
    del study["rows"][0]
    with pytest.raises(ValueError, match=r"study rows by \(seed, budget\): rows do not cover"):
        S.join_rows(study, art)


@pytest.mark.slow
def test_scoring_without_the_finer_reference_stops_before_publication(reference_tree, tmp_path):
    results = tmp_path / "ck"
    shutil.copytree(reference_tree, results)
    S.train(SHUFFLED, results, "cpu")
    (results / S.REFERENCE / "finer.npz").unlink()
    with pytest.raises(FileNotFoundError, match="finer.npz"):
        S.score(SHUFFLED, tmp_path / "out" / "results", results, "cpu")
    assert files_under(tmp_path / "out") == []


def test_a_materially_different_recomputed_D_is_refused():
    S._check_D("0_0", 1.0 + 1e-12, 1.0)
    for fresh in (1.0 + 1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="0_0: recomputed D_pi .* differs from the scored 1.0"):
            S._check_D("0_0", fresh, 1.0)


def test_train_never_reads_an_existing_checkpoint(tmp_path, monkeypatch):
    settings = dict(S.PAPER, seeds=[0], budgets=[0, 2], batch=16)
    product = tmp_path / "results" / "state_nonlinear"
    (product / "ckpt").mkdir(parents=True)
    for name in ("0_0.pt", "2_0.pt"):
        (product / "ckpt" / name).write_bytes(b"not a checkpoint")
    (product / "checkpoints.json").write_text("{not json", encoding="utf-8")

    def refuse(*a, **k):
        raise AssertionError("train read a checkpoint")
    monkeypatch.setattr(torch, "load", refuse)
    S.train(settings, tmp_path / "results", "cpu")
    index = json.loads((product / "checkpoints.json").read_text(encoding="utf-8"))
    assert sorted(index["cells"]) == ["0_0", "2_0"]
    assert all((product / c["path"]).read_bytes() != b"not a checkpoint" for c in index["cells"].values())
