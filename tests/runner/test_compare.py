"""Comparing a fresh results tree with the saved one: cohorts matched by cell, the size and location of the largest
difference of each field, structural mismatches, and other result files compared value by value."""
import copy
import json

import numpy as np
import pytest

from experiments import compare, runner

CHANNELS = ("E_X0", "E_YT", "E_CX", "E_CY")
PARTS = ("D_X", "D_Y", "D_Z", "D_U", "D_M")


def _cohort(parts=True):
    """A two-seed, two-budget inventory artifact: in cell (budget b, seed s) every channel is 1 + b + s and, with
    parts, every error component is 2 + b + s, so E_pi_plugin = 4 (1 + b + s) and D_pi = 5 (2 + b + s). The pilot
    seed is 100 + s, the scoring seed 200 + s and the index of the maximum 39."""
    rows = []
    for b in (0, 25):
        for s in (0, 1):
            row = dict(budget=b, train_seed=s, ckpt=f"ckpt/{b}_{s}.pt", pilot_seed=100 + s, score_seed=200 + s,
                       i_star=39, E_pi_plugin=4.0 * (1 + b + s), D_pi=5.0 * (2 + b + s),
                       **{c: 1.0 + b + s for c in CHANNELS})
            if parts:
                row.update({p: 2.0 + b + s for p in PARTS})
            rows.append(row)
    return dict(benchmark="lqinventory", B_A=8, B_B=4, N=40, fingerprint=dict(torch="2.6.0+cpu", device_norm="cpu"),
                rows=rows)


def test_equal_cohorts_are_identical_in_every_field_whatever_the_row_order():
    saved = _cohort()
    fresh = dict(saved, rows=list(reversed(copy.deepcopy(saved["rows"]))), fingerprint=dict(torch="other"))
    found = compare.compare_cohort(fresh, saved)
    assert found["cells"] == 4 and found["only_fresh"] == found["only_saved"] == []
    assert set(found["fields"]) == {"E_pi_plugin", "D_pi", *CHANNELS, *PARTS}
    assert all(record == {"differing": 0} for record in found["fields"].values())
    assert found["problems"] == [] and found["i_star"] == {"differing": 0}


def test_two_components_that_cancel_are_found_although_the_total_is_unchanged():
    """In cell (25, 1), where every component is 28, D_X is raised by 3 and D_Y lowered by 3: D_pi is untouched and
    reported identical, while D_X and D_Y each differ in that one cell by 3, a relative 3/28. In cell (0, 0), where
    every channel is 1, E_CY is raised by 0.5: a smaller absolute difference than nothing else in E_CY, and the
    largest relative one, 0.5."""
    saved, fresh = _cohort(), _cohort()
    cell = lambda art, b, s: next(r for r in art["rows"] if (r["budget"], r["train_seed"]) == (b, s))
    cell(fresh, 25, 1)["D_X"] += 3.0
    cell(fresh, 25, 1)["D_Y"] -= 3.0
    cell(fresh, 0, 0)["E_CY"] += 0.5
    fields = compare.compare_cohort(fresh, saved)["fields"]
    assert fields["D_pi"] == {"differing": 0}
    for part, value in (("D_X", 31.0), ("D_Y", 25.0)):
        assert fields[part]["differing"] == 1
        want = dict(budget=25, train_seed=1, ckpt="ckpt/25_1.pt", fresh=value, saved=28.0)
        assert fields[part]["largest_absolute"] == dict(want, difference=3.0)
        assert fields[part]["largest_relative"] == dict(want, difference=pytest.approx(3.0 / 28.0, rel=1e-15))
    assert fields["E_CY"]["largest_relative"] == dict(budget=0, train_seed=0, ckpt="ckpt/0_0.pt", fresh=1.5,
                                                      saved=1.0, difference=0.5)


def test_a_saved_zero_that_became_nonzero_has_an_infinite_relative_difference():
    saved, fresh = _cohort(), _cohort()
    saved["rows"][0]["D_M"], fresh["rows"][0]["D_M"] = 0.0, 1e-30
    record = compare.compare_cohort(fresh, saved)["fields"]["D_M"]
    assert record["largest_relative"]["difference"] == float("inf")
    assert record["largest_absolute"]["difference"] == 1e-30


def test_components_carried_by_one_side_only_are_listed_and_the_rest_compared():
    found = compare.compare_cohort(_cohort(parts=True), _cohort(parts=False))
    assert found["only_fresh"] == sorted(PARTS) and found["only_saved"] == []
    assert set(found["fields"]) == {"E_pi_plugin", "D_pi", *CHANNELS}


@pytest.mark.parametrize("change, match", [
    (lambda art: art.update(B_A=16), "B_A is 16 in the fresh scores and 8 in the saved ones"),
    (lambda art: art.update(benchmark="validation"), "benchmark is 'validation' in the fresh"),
    (lambda art: art["rows"].pop(), r"only in the saved ones \[\(25, 1\)\]"),
    (lambda art: art["rows"][0].update(train_seed=7, ckpt="ckpt/0_7.pt"),
     r"only in the fresh scores \[\(0, 7\)\], only in the saved ones \[\(0, 0\)\]"),
    (lambda art: art["rows"].append(dict(art["rows"][0])), r"cell \(0, 0\) is scored more than once"),
    (lambda art: art["rows"][1].update(ckpt="ckpt/0_0.pt"), r"cell \(0, 1\) links the checkpoint 'ckpt/0_0.pt'"),
])
def test_a_different_cohort_is_a_structural_mismatch_and_its_numbers_are_not_compared(change, match):
    fresh = _cohort()
    change(fresh)
    with pytest.raises(compare.StructuralMismatch, match=match):
        compare.compare_cohort(fresh, _cohort())


def test_other_documents_are_compared_value_by_value_without_their_run_entries():
    """The timing and the build differ and are ignored. The second row's value 2.0 became 2.5, a key exists on one
    side only and a list is one entry longer: one numeric difference at its path and two descriptions."""
    saved = dict(elapsed_s=1.0, fingerprint=dict(torch="a"), rows=[dict(v=1.0), dict(v=2.0)], grids=[20, 40])
    fresh = dict(elapsed_s=9.0, fingerprint=dict(torch="b"), rows=[dict(v=1.0), dict(v=2.5)], grids=[20, 40, 80],
                 extra=True)
    numeric, other = compare.compare_values(fresh, saved)
    assert numeric == [("/rows[1]/v", 2.5, 2.0)]
    assert other == ["/extra: only in the fresh file", "/grids: 3 entries in the fresh file, 2 in the saved one"]


def _trees(tmp_path):
    """A saved tree and a fresh copy of it holding the inventory cohort, one copied closed-form result and one
    recomputed result."""
    for side in ("saved", "fresh"):
        root = tmp_path / side
        (root / "lqinventory").mkdir(parents=True)
        (root / "lqinventory" / "scores.json").write_text(json.dumps(_cohort()), encoding="utf-8")
        (root / "lqinventory" / "checkpoints.json").write_text("{}", encoding="utf-8")
        (root / "closed.json").write_text(json.dumps(dict(rows=[1.0])), encoding="utf-8")
        (root / "study.json").write_text(json.dumps(dict(elapsed_s=float(side == "fresh"), rows=[dict(v=3.0)])), encoding="utf-8")
    return tmp_path / "fresh", tmp_path / "saved"


def test_trees_report_each_file_and_the_checkpoint_of_the_largest_difference(tmp_path):
    """The fresh inventory scores differ from the saved ones in D_pi of cell (25, 0) only. The report names that
    cell's checkpoint, says the copied result is the same file and that the recomputed one is equal once its timing
    is set aside; the checkpoint index is not a result and is not compared."""
    fresh, saved = _trees(tmp_path)
    art = _cohort()
    art["rows"][2]["D_pi"] *= 1.5
    (fresh / "lqinventory" / "scores.json").write_text(json.dumps(art), encoding="utf-8")
    lines = []
    assert compare.compare_trees(fresh, saved, out=lines.append) == 0
    report = "\n".join(lines)
    assert "lqinventory/scores.json  [lqinventory: fresh torch 2.6.0+cpu on cpu, saved torch 2.6.0+cpu on cpu]" in report
    assert "D_pi         differs in 1 cells" in report and "25_0 (ckpt/25_0.pt: fresh 202.5, saved 135.0)" in report
    assert "E_pi_plugin  identical" in report
    assert "\n    4 matching checkpoint IDs\n" in report
    assert "closed.json\n    the same file byte for byte" in report
    assert "study.json\n    every compared value is equal" in report
    assert "checkpoints.json" not in report and "3 result files checked; 0 structural mismatches" in report


def test_a_structural_mismatch_or_a_missing_counterpart_gives_exit_status_1(tmp_path, capsys):
    fresh, saved = _trees(tmp_path)
    assert compare.main([str(fresh), str(saved)]) == 0
    art = _cohort()
    art["B_B"] = 400
    (fresh / "lqinventory" / "scores.json").write_text(json.dumps(art), encoding="utf-8")
    (saved / "closed.json").unlink()
    assert compare.main([str(fresh), str(saved)]) == 1
    out = capsys.readouterr().out
    assert "STRUCTURAL MISMATCH: lqinventory/scores.json: B_B is 400" in out
    assert "closed.json\n    STRUCTURAL MISMATCH: no saved counterpart" in out
    assert "2 structural mismatches" in out


def test_the_compare_mode_reads_rerun_against_results_and_an_empty_rerun_is_an_error(tmp_path, monkeypatch, capsys):
    fresh, saved = _trees(tmp_path)
    monkeypatch.setattr(runner, "RESULTS", saved)
    monkeypatch.setattr(runner, "RERUN", tmp_path / "rerun")
    assert runner.main(["compare"]) == 1
    assert "run ./run.sh --rescore or --retrain first" in capsys.readouterr().err
    (tmp_path / "rerun").mkdir()
    fresh.rename(tmp_path / "rerun" / "results")
    assert runner.main(["compare"]) == 0
    assert "3 result files checked; 0 structural mismatches" in capsys.readouterr().out


def test_a_cell_missing_a_field_is_named_and_every_other_cell_is_still_compared():
    """D_pi is deleted from cell (0, 0) and raised by 1000 in cell (0, 1): the first is a structural problem naming
    the cell, the second is reported as the largest difference of D_pi. A component absent from one row only is a
    problem as well, and one absent from every row of a side stays a note (above)."""
    saved, fresh = _cohort(), _cohort()
    del fresh["rows"][0]["D_pi"]
    fresh["rows"][1]["D_pi"] += 1000.0
    del fresh["rows"][2]["D_X"]
    found = compare.compare_cohort(fresh, saved)
    assert found["problems"] == ["D_pi is missing from 1 cells of the fresh scores, first 0_0",
                                 "D_X is missing from 1 cells of the fresh scores, first 25_0"]
    assert found["fields"]["D_pi"]["differing"] == 1
    assert found["fields"]["D_pi"]["largest_absolute"]["difference"] == 1000.0
    assert found["fields"]["D_X"]["differing"] == 0 and found["only_fresh"] == found["only_saved"] == []


def test_a_different_sampling_identity_or_an_invalid_index_is_structural_and_a_moved_index_is_not():
    saved, fresh = _cohort(), _cohort()
    fresh["rows"][0]["score_seed"] = 999
    fresh["rows"][1]["pilot_seed"] = 5
    fresh["rows"][2]["i_star"] = -5
    fresh["rows"][3]["i_star"] = 38
    found = compare.compare_cohort(fresh, saved)
    assert found["problems"] == ["pilot_seed differs in 1 cells, first 0_1: fresh 5, saved 101",
                                 "score_seed differs in 1 cells, first 0_0: fresh 999, saved 200",
                                 "i_star is not an integer of 0 to 39 in 1 cells of the fresh scores, first 25_0: -5"]
    assert found["i_star"] == dict(differing=1, budget=25, train_seed=1, fresh=38, saved=39)
    moved = _cohort()
    moved["rows"][0]["i_star"] = 38
    assert compare.compare_cohort(moved, saved)["problems"] == []
    one_sided = _cohort()
    del one_sided["rows"][0]["i_star"]
    for pair in ((one_sided, saved), (saved, one_sided)):
        assert compare.compare_cohort(*pair)["problems"] == ["i_star is carried by only one side in 1 cells, first 0_0"]


def test_arrays_of_an_npz_archive_must_match_in_name_and_shape_and_their_values_are_reported(tmp_path):
    saved, fresh = tmp_path / "saved.npz", tmp_path / "fresh.npz"
    np.savez(saved, a=np.arange(4.0), b=np.ones((2, 3)), c=np.zeros(2))
    np.savez(fresh, a=np.arange(4.0) + [0, 0, 1e-9, 0], b=np.ones((3, 2)), foo=np.zeros(1))
    numeric, other = compare.compare_npz(fresh, saved)
    assert other == ["b: shape (3, 2) in the fresh file, (2, 3) in the saved one", "c: only in the saved file",
                     "foo: only in the fresh file"]
    assert numeric == [("a", 1, pytest.approx(1e-9, rel=1e-3), pytest.approx(1e-9 / 2, rel=1e-3))]


def _incomplete(tmp_path):
    """The trees of _trees with the saved side also holding a file a run must write (study2.json), the NPZ archive
    and the files that a run need not write: the checkpoint index, the blind seal, the tuning sweep and the
    reference tables."""
    fresh, saved = _trees(tmp_path)
    (saved / "study2.json").write_text(json.dumps(dict(rows=[1.0])), encoding="utf-8")
    np.savez(saved / "lqinventory" / "ensembles.npz", a=np.arange(3.0))
    for rel in ("linear/lsmc/blind_epi.json", "linear/lsmc/tuning/t.json", "state_nonlinear/reference/r.json"):
        (saved / rel).parent.mkdir(parents=True, exist_ok=True)
        (saved / rel).write_text("{}", encoding="utf-8")
    return fresh, saved


def test_the_saved_outputs_a_run_must_write_are_required_and_its_inputs_are_not(tmp_path, capsys):
    fresh, saved = _incomplete(tmp_path)
    assert compare.main([str(fresh), str(saved)]) == 1
    out = capsys.readouterr().out
    assert "study2.json\n    STRUCTURAL MISMATCH: no fresh counterpart" in out
    assert "lqinventory/ensembles.npz\n    STRUCTURAL MISMATCH: no fresh counterpart" in out
    assert "2 structural mismatches" in out
    np.savez(fresh / "lqinventory" / "ensembles.npz", foo=np.zeros(1))
    (fresh / "study2.json").write_text(json.dumps(dict(rows=[1.0])), encoding="utf-8")
    assert compare.main([str(fresh), str(saved)]) == 1
    out = capsys.readouterr().out
    assert "a: only in the saved file" in out and "foo: only in the fresh file" in out
    assert "1 structural mismatches" in out
    np.savez(fresh / "lqinventory" / "ensembles.npz", a=np.arange(3.0) + 1e-9)
    assert compare.main([str(fresh), str(saved)]) == 0
    assert "a: 3 entries differ" in capsys.readouterr().out


def test_a_truncated_result_and_the_known_archive_differences(tmp_path, capsys):
    """Truncating a result to one row is structural; the entry that only the saved discrete sweeps carry, the gate of
    the saved continuous-time comparisons and the summaries only their fresh files carry are reported and not
    counted, and the same entries in any other file are structural."""
    fresh, saved = _trees(tmp_path)
    (fresh / "linear" / "discrete").mkdir(parents=True)
    (saved / "linear" / "discrete").mkdir(parents=True)
    (saved / "linear" / "discrete" / "base.json").write_text(json.dumps(dict(v=1.0, smallness=dict(lhs=1))))
    (fresh / "linear" / "discrete" / "base.json").write_text(json.dumps(dict(v=1.0)))
    assert compare.main([str(fresh), str(saved)]) == 0
    assert "/smallness: only in the saved file (known archive difference)" in capsys.readouterr().out
    (saved / "linear" / "continuous").mkdir(parents=True)
    (fresh / "linear" / "continuous").mkdir(parents=True)
    for name in ("main", "other"):
        (saved / "linear" / "continuous" / f"{name}.json").write_text(
            json.dumps(dict(v=1.0, gate_constants=dict(GATE_C_UPPER=5.0), summary=dict(a=1.0))))
        (fresh / "linear" / "continuous" / f"{name}.json").write_text(
            json.dumps(dict(v=1.0, summary=dict(a=1.0, Dc_pert_over_Epi_plus_R_max=dict(ratio=1.0, N=15),
                                                log_fit_excluded=dict(R_proxy=[])))))
    assert compare.main([str(fresh), str(saved)]) == 1
    out = capsys.readouterr().out
    assert out.count("(known archive difference)") == 4 and "2 structural mismatches" not in out
    assert "continuous/other.json\n    /gate_constants: only in the saved file\n" in out
    assert "1 structural mismatches" in out
    (saved / "linear" / "continuous" / "other.json").unlink()
    (fresh / "linear" / "continuous" / "other.json").unlink()
    assert compare.main([str(fresh), str(saved)]) == 0
    capsys.readouterr()
    (saved / "study.json").write_text(json.dumps(dict(rows=[dict(v=3.0), dict(v=4.0)])), encoding="utf-8")
    assert compare.main([str(fresh), str(saved)]) == 1
    out = capsys.readouterr().out
    assert "/rows: 1 entries in the fresh file, 2 in the saved one" in out and "1 structural mismatches" in out


def _control(order=(0, 1)):
    """An inventory control study of two refinements and two identity rechecks, each collection in the order given."""
    cell = lambda b, s, v: dict(budget=b, train_seed=s, summary=dict(E=v, D=2 * v))
    check = lambda b, d: dict(budget=b, train_seed=6, diff=d)
    refinement, recheck = [cell(3200, 8, 1.0), cell(3200, 5, 2.0)], [check(0, 0.5), check(25, 0.25)]
    return dict(refinement=[refinement[i] for i in order], identity_recheck=[recheck[i] for i in order])


def _control_difference(fresh, saved):
    return compare.compare_values(fresh, saved, keyed=compare.KEYED_LISTS["lqinventory/control.json"])


def test_the_selected_checkpoints_of_the_inventory_study_are_matched_by_cell_and_not_by_position():
    """Swapping complete rows of either collection reports nothing, a changed measurement is reported at its
    checkpoint, a different selection names the checkpoint on each side, and the same swap in a list that is not keyed
    is still reported."""
    assert _control_difference(_control(order=(1, 0)), _control()) == ([], [])
    fresh = _control()
    fresh["refinement"][1]["summary"]["E"] = 2.5
    fresh["identity_recheck"][0]["diff"] = 0.75
    numeric, other = _control_difference(fresh, _control(order=(1, 0)))
    assert other == [] and sorted(numeric) == [("/identity_recheck[budget=0, train_seed=6]/diff", 0.75, 0.5),
                                               ("/refinement[budget=3200, train_seed=5]/summary/E", 2.5, 2.0)]
    fresh = _control()
    fresh["refinement"][1]["budget"] = 1600
    _, other = _control_difference(fresh, _control())
    assert other == ["/refinement[budget=1600, train_seed=5]: only in the fresh file",
                     "/refinement[budget=3200, train_seed=5]: only in the saved file"]
    assert compare.compare_values(_control(order=(1, 0)), _control())[0] != []


def test_the_known_archive_entries_of_the_inventory_and_mark_studies(tmp_path, capsys):
    """The constants of the retired bound, each frozen-pilot row's copy of E_artifact, the scalar jump intensity of the
    matched-channel studies and the batch of a retrained state-nonlinear study are reported and not counted; the same
    entries on the other side, any other missing field and a different recorded batch are structural."""
    saved_docs = {"lqinventory/control.json": dict(constants=dict(C_inv=1.0, C_goal=2.0, k_max=3.0),
                                                   frozen_pilot=[dict(E_artifact=1.0, E_frozen_pilot_original_batch=1.0)] * 2),
                  "marks/matched_beta2.json": dict(params=dict(Lambda=1.0, nu1=1.0)),
                  "state_nonlinear/study.json": dict(_config=dict(N=40), rows=[dict(v=1.0)])}
    fresh_docs = {"lqinventory/control.json": dict(constants=dict(C_inv=1.0), frozen_pilot=[dict(E_artifact=1.0)] * 2),
                  "marks/matched_beta2.json": dict(params=dict(Lambda=1.0)),
                  "state_nonlinear/study.json": dict(_config=dict(N=40, batch=2048), rows=[dict(v=1.0)])}

    def run(fresh, saved):
        for side, docs in (("fresh", fresh), ("saved", saved)):
            for rel, doc in docs.items():
                (tmp_path / side / rel).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / side / rel).write_text(json.dumps(doc), encoding="utf-8")
        status = compare.main([str(tmp_path / "fresh"), str(tmp_path / "saved")])
        return status, capsys.readouterr().out

    status, out = run(fresh_docs, saved_docs)
    assert status == 0 and out.count("(known archive difference)") == 6 and "0 structural mismatches" in out
    status, out = run(saved_docs, fresh_docs)
    assert status == 1 and "3 structural mismatches" in out and "(known archive difference)" not in out
    broken, saved_batch = copy.deepcopy(fresh_docs), copy.deepcopy(saved_docs)
    del broken["lqinventory/control.json"]["constants"]["C_inv"]
    del broken["lqinventory/control.json"]["frozen_pilot"][1]["E_artifact"]
    broken["state_nonlinear/study.json"]["_config"]["batch"] = 1024
    saved_batch["state_nonlinear/study.json"]["_config"]["batch"] = 2048
    status, out = run(broken, saved_batch)
    assert status == 1 and "1 structural mismatches" in out and "at /_config/batch (fresh 1024, saved 2048)" in out
    assert "/constants/C_inv: only in the saved file" in out and "/frozen_pilot[1]/E_artifact: only in the saved file" in out
