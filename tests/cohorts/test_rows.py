"""Checks of saved score rows on single prescribed cells."""
import pytest


from experiments.common.rowchecks import check_split_artifact, check_split_rows, checkpoint_relpath


def _row(budget=0, seed=0, **kw):
    """A valid scored row: the four channels sum to E_pi_plugin."""
    return {**dict(budget=budget, train_seed=seed, E_pi_plugin=1.0, D_pi=2.0, E_X0=0.0, E_YT=0.25, E_CX=0.25,
                   E_CY=0.5), **kw}


def _cohort():
    return [_row(b, s) for b in (0, 5) for s in (0, 1)]


def test_a_negative_error_component_is_rejected_although_the_components_sum_to_the_total():
    """D_pi = 3 and (D_X, D_Y, D_Z, D_U, D_M) = (4, -1, 0, 0, 0) add up, but D_Y is a negative squared error."""
    row = dict(budget=0, train_seed=0, E_pi_plugin=1.0, D_pi=3.0, E_X0=0.0, E_YT=0.25, E_CX=0.25, E_CY=0.5,
               D_X=4.0, D_Y=-1.0, D_Z=0.0, D_U=0.0, D_M=0.0)
    check_split_rows([dict(row, D_X=2.0, D_Y=1.0)], [0], [0])
    with pytest.raises(ValueError, match=r"cell \(budget 0, seed 0\): D_Y=-1.0 not finite and nonnegative"):
        check_split_rows([row], [0], [0])


def test_an_artifact_header_that_contradicts_the_requested_run_is_rejected():
    art = dict(benchmark="bench", B_A=20, B_B=10, rows=[_row(ckpt=checkpoint_relpath(0, 0))])
    check_split_artifact(art, [0], [0], 20, 10, benchmark="bench")
    for header, match in ((dict(B_A=21), r"\(B_A, B_B\) = \(21, 10\) != \(20, 10\)"),
                          (dict(B_B=11), r"\(B_A, B_B\) = \(20, 11\)"),
                          (dict(benchmark="other"), "records benchmark 'other', expected 'bench'")):
        with pytest.raises(ValueError, match=match):
            check_split_artifact(dict(art, **header), [0], [0], 20, 10, benchmark="bench")


def test_a_row_scored_on_another_cohorts_or_cell_s_checkpoint_is_rejected_by_the_artifact_reader():
    """The header is right, but one row names the checkpoint of the other strength, or of another cell, of the same
    budget and seed; the reader names the cell and opens no checkpoint file."""
    rows = [_row(b, s, ckpt=checkpoint_relpath(b, s)) for b in (0, 5) for s in (0, 1)]
    art = dict(benchmark="bench_1", B_A=20, B_B=10, rows=rows)
    check_split_artifact(art, [0, 5], [0, 1], 20, 10, benchmark="bench_1")
    for ckpt in ("../bench_0/ckpt/5_1.pt", checkpoint_relpath(0, 1), None):
        bad = dict(art, rows=rows[:3] + [dict(rows[3], ckpt=ckpt)])
        with pytest.raises(ValueError, match=r"not scored on the bench_1 checkpoint of their own cell \(cells \['5_1'\]\)"):
            check_split_artifact(bad, [0, 5], [0, 1], 20, 10, benchmark="bench_1")


@pytest.mark.parametrize("change, match", [
    (dict(E_CX=1.0), "channels do not sum to E_pi_plugin"),
    (dict(D_pi=None), r"D_pi=None not finite and nonnegative"),
])
def test_nonnegative_channels_with_the_wrong_sum_and_a_null_score_are_rejected(change, match):
    with pytest.raises(ValueError, match=match):
        check_split_rows([_row(**change)], [0], [0])


def test_independently_rounded_channels_pass_but_a_tiny_negative_square_and_a_real_gap_fail():
    """0.1 + 0.2 differs from 0.3 by one rounding step, which is consistent; a squared channel of -1e-300 is not a
    square even though the sum would still agree, and a 1e-9 relative gap is no round-off."""
    rounded = dict(E_pi_plugin=0.3, E_X0=0.1, E_YT=0.2, E_CX=0.0, E_CY=0.0)
    assert 0.1 + 0.2 != 0.3
    check_split_rows([_row(**rounded)], [0], [0])
    with pytest.raises(ValueError, match="E_CX=-1e-300 not finite and nonnegative"):
        check_split_rows([_row(**dict(rounded, E_CX=-1e-300))], [0], [0])
    with pytest.raises(ValueError, match="channels do not sum to E_pi_plugin"):
        check_split_rows([_row(**dict(rounded, E_pi_plugin=0.3 * (1 + 1e-9)))], [0], [0])


def test_a_duplicate_row_cannot_stand_in_for_an_expected_cell():
    with pytest.raises(ValueError, match=r"duplicate \[\(5, 0\)\].*missing \[\(6, 0\)\]"):
        check_split_rows([_row(5), _row(5)], [5, 6], [0])


@pytest.mark.parametrize("field", ["budget", "train_seed"])
@pytest.mark.parametrize("bad", [False, True, 0.0, 1.0, "0", None])
def test_a_saved_identifier_that_is_not_an_integer_names_its_field_although_it_may_equal_a_cell(field, bad):
    """False == 0 and 0.0 == 0, so the cell identity alone would accept them."""
    check_split_rows(_cohort()[::-1], [0, 5], [0, 1])          # genuine integer zero, in any order
    rows = _cohort()
    rows[0][field] = bad
    with pytest.raises(ValueError, match=rf"row 0 has {field}={bad!r}, not a nonnegative integer"):
        check_split_rows(rows, [0, 5], [0, 1])
