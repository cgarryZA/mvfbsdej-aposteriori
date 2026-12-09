"""The committed results carry every setting their writers record, so a fresh run with identical measurements has no
structural mismatch against them, and a missing result field is still reported."""
import copy
import shutil

import pytest

from experiments import compare
from experiments.common import results_io
from experiments.lqinventory import control
from experiments.marks import cutoff as cutoff_study
from experiments.solver_comparisons import candidate_stats_effectivity as cse
from experiments.solver_comparisons import heldout_objective as heldout
from experiments.runner import ROOT
from tests.cohorts import test_candidate_statistics as cse_tests
from tests.cohorts import test_heldout_objective as heldout_tests

RESULTS = ROOT / "results"
CUTOFF, HELDOUT = "marks/cutoff.json", "solver_comparisons/heldout_objective.json"
CANDIDATES, CONTROL = "solver_comparisons/candidate_stats_effectivity.json", "lqinventory/control.json"
INVENTORY_GRID = 40


def _saved(rel):
    return results_io.read_json(RESULTS / rel)


def _fields(doc):
    return set(doc) - compare.RUN_ENTRIES


def _compare(tmp_path, name, rel, doc):
    """(structural mismatches, report lines) of comparing the fresh file doc, kept under tmp_path / name, with the
    saved file rel."""
    (tmp_path / "saved" / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RESULTS / rel, tmp_path / "saved" / rel)
    results_io.write_json(tmp_path / name / rel, doc)
    lines = []
    return compare.compare_trees(tmp_path / name, tmp_path / "saved", out=lines.append), lines


def _replay(tmp_path, rel, written, measurement):
    """Compare fresh trees against a tree holding the saved file. A fresh file has the fields of written, a document
    the writer produced, and the saved value wherever the saved file has the field. Returns the number of structural
    mismatches for the fresh file and for the same file without its field measurement."""
    saved = _saved(rel)
    fresh = {key: saved.get(key, value) for key, value in written.items()}
    without = {key: value for key, value in fresh.items() if key != measurement}
    return [_compare(tmp_path, name, rel, doc)[0] for name, doc in (("whole", fresh), ("without", without))]


@pytest.fixture(scope="module")
def inventory_written(tmp_path_factory):
    """The result the inventory control writer produces on the shipped checkpoints with every sample size reduced, and
    with the selected checkpoints of the refinements and identity rechecks named as in the saved file, whose
    measured choices the reduced samples do not reproduce. Its rows, keys and nesting are those of the production
    result."""
    out = tmp_path_factory.mktemp("inventory")
    (out / "lqinventory").mkdir()
    scores = dict(_saved("lqinventory/scores.json"), B_A=2000, B_B=1000)
    results_io.write_json(out / "lqinventory" / "scores.json", scores)
    settings = dict(control.PAPER, B_A=2000, B_B=1000, ensembles_A=2, ensembles_B=2, npart=32, n_boot=3, refine_npart=32,
                    population_size=32, identity_recheck_ensembles=2)
    written = results_io.read_json(control.score(settings, str(out), str(RESULTS), "cpu"))
    saved = _saved(CONTROL)
    for name in ("refinement", "identity_recheck"):
        assert len(written[name]) == len(saved[name])
        for fresh_row, saved_row in zip(written[name], saved[name]):
            fresh_row.update({k: saved_row[k] for k in ("budget", "train_seed", "cohort") if k in saved_row})
    return written


def test_the_cutoff_writer_records_no_setting_that_the_committed_file_lacks(tmp_path):
    settings = dict(cutoff_study.PAPER, grids=[4], n_paths=8, modes=["Uon"], eps_amp=[0.1], extra_seeds=[1],
                    trunc_paths=6, trunc_sweep=[0.5], trunc_N=4)
    written = results_io.read_json(cutoff_study.compute(settings, str(tmp_path / "written")))
    saved = _saved(CUTOFF)
    assert _fields(written) == _fields(saved)
    for key in ("trunc_paths", "trunc_N", "trunc_amp"):
        assert saved[key] == cutoff_study.PAPER[key]
    assert _replay(tmp_path, CUTOFF, written, "truncation_sweep") == [0, 1]


def test_the_heldout_writer_records_no_setting_that_the_committed_file_lacks(tmp_path, monkeypatch):
    heldout_tests._patch_scoring(monkeypatch, [], [(0, 0)])
    written = results_io.read_json(heldout.score(dict(heldout.PAPER, n_paths=7), str(tmp_path / "written"),
                                                 str(tmp_path / "ckpt"), "cpu"))
    saved = _saved(HELDOUT)
    assert _fields(written) == _fields(saved)
    assert saved["studies"] == heldout.PAPER["studies"]
    assert {r["study"] for r in saved["rows"]} == set(saved["studies"])
    assert _replay(tmp_path, HELDOUT, written, "rows") == [0, 1]


def test_the_candidate_statistics_writer_records_no_setting_that_the_committed_file_lacks(tmp_path, monkeypatch):
    written = results_io.read_json(cse_tests._score(monkeypatch, str(tmp_path / "written"), cse_tests._Adapter()))
    saved = _saved(CANDIDATES)
    assert _fields(written) == _fields(saved)
    for key in ("benchmarks", "B_A", "B_B", "B_C", "C_CHUNK"):
        assert saved[key] == cse.PAPER[key]
    assert _replay(tmp_path, CANDIDATES, written, "rows") == [0, 1]


def test_the_inventory_control_writer_records_no_setting_that_the_committed_file_lacks(tmp_path, inventory_written):
    """The configuration is the committed one, and every key of the writer's nested rows is in the committed file or a
    named archive difference, with nothing of the file but those entries missing."""
    assert _saved(CONTROL)["_config"] == control.config_record(control.PAPER, INVENTORY_GRID)
    assert _fields(inventory_written) == _fields(_saved(CONTROL))
    count, lines = _compare(tmp_path, "fresh", CONTROL, inventory_written)
    assert count == 0
    known = [line.strip() for line in lines if "(known archive difference)" in line]
    assert sorted(known) == sorted([f"/constants/{k}: only in the saved file (known archive difference)"
                                    for k in ("C_goal", "k_max")]
                                   + [f"/frozen_pilot[{i}]/E_frozen_pilot_original_batch: only in the saved file "
                                      f"(known archive difference)" for i in range(len(_saved(CONTROL)["frozen_pilot"]))])


@pytest.mark.parametrize("remove, reported", [
    (lambda d: d["constants"].pop("C_inv"), "/constants/C_inv: only in the saved file"),
    (lambda d: d["cells"][3]["A"]["D_components"].pop("D_U"), "/cells[3]/A/D_components/D_U: only in the saved file"),
    (lambda d: d["reference"]["1"]["B"].pop("E_ref"), "/reference/1/B/E_ref: only in the saved file"),
    (lambda d: d["selection"]["rows"][2].pop("picks"), "/selection/rows[2]/picks: only in the saved file"),
    (lambda d: d["refinement"][1]["summary"].pop("regret_se"), "/summary/regret_se: only in the saved file"),
    (lambda d: d["frozen_pilot"][4].pop("E_frozen_population"), "/frozen_pilot[4]/E_frozen_population: only in the saved file"),
    (lambda d: d["identity_recheck"][0].pop("z_fresh"), "/z_fresh: only in the saved file"),
])
def test_a_nested_result_missing_from_the_inventory_writer_is_a_structural_mismatch(tmp_path, inventory_written, remove, reported):
    doc = copy.deepcopy(inventory_written)
    remove(doc)
    count, lines = _compare(tmp_path, "fresh", CONTROL, doc)
    assert count == 1 and any(reported in line for line in lines)


def test_an_archive_without_a_setting_the_writer_records_is_a_structural_mismatch(tmp_path):
    saved = _saved(CONTROL)
    del saved["_config"]["late"]
    results_io.write_json(tmp_path / "saved" / CONTROL, saved)
    results_io.write_json(tmp_path / "fresh" / CONTROL, dict(saved, _config=control.config_record(control.PAPER, INVENTORY_GRID)))
    lines = []
    assert compare.compare_trees(tmp_path / "fresh", tmp_path / "saved", out=lines.append) == 1
    assert any("/_config/late: only in the fresh file" in line for line in lines)
