"""Range and kernel directions of the vector benchmark, their frozen calibration and the entry points of the rank-case
study."""
import json

import numpy as np
import pytest

from experiments import vector as study
from mvfbsdej.vector import (DIRECTIONAL_MODES, make_case, perturb, simulate_exact,
                                        trivial_direction)
from tests.helpers import PREVIOUS, previous_result

# Worked projections of the input (1, 0): onto ran(G^T) = span(1, 0.5) of the wide G = [[1, 0.5]], and onto
# ran(G) = span(1, 0.5) of the tall G = [[1], [0.5]]; the orthogonal remainders lie in ker G and ker G^T.
RANGE, KERNEL = np.array([0.8, 0.4]), np.array([0.2, -0.4])


def _input_one_zero(n, m):
    """A one-path, one-step reference whose raw directional fields sin(X) + t and cos(Y) + t equal (1, 0) at t = 0
    and t = 1 on the side of dimension 2; the other side is zero."""
    X = np.zeros((1, 2, n))
    Y = np.zeros((1, 2, m))
    if n == 2:
        X[0, 0] = [np.pi / 2, 0.0]           # sin = (1, 0)
        X[0, 1] = [0.0, -np.pi / 2]          # sin = (0, -1), plus t = 1 gives (1, 0)
    if m == 2:
        Y[0, 0] = [0.0, np.pi / 2]           # cos = (1, 0)
        Y[0, 1] = [np.pi / 2, np.pi]         # cos = (0, -1), plus t = 1 gives (1, 0)
    return dict(X=X, Y=Y, Z=None, U=None)


@pytest.mark.parametrize("case, G, modes, side", [
    ("m<n", [[1.0, 0.5]], ("Xran", "Xker"), 0),
    ("m>n", [[1.0], [0.5]], ("Yran", "Yker"), 1)])
def test_range_and_kernel_directions_of_the_input_one_zero(case, G, modes, side):
    p = make_case(case)
    assert np.array_equal(p["G"], G)
    ex = _input_one_zero(p["n"], p["m"])
    field = ex["XY"[side]]
    shifts = {}
    for mode, expected in zip(modes, (RANGE, KERNEL)):
        out = perturb(ex, mode, 0.1, G=p["G"], dir_scale=2.0)
        shifts[mode] = (out[side] - field)[0] / 2.0
        assert np.allclose(shifts[mode], [expected, expected]), (mode, shifts[mode])
    # The kernel direction is annihilated by G (or G^T), the range direction is not.
    A = p["G"] if side == 0 else p["G"].T
    assert np.allclose(A @ shifts[modes[1]][0], 0.0) and not np.allclose(A @ shifts[modes[0]][0], 0.0)


# Orthogonal projectors of the directional modes of each rank case (None: a zero-dimensional subspace).
PROJECTORS = {
    "m<n": {"Xran": [[0.8, 0.4], [0.4, 0.2]], "Xker": [[0.2, -0.4], [-0.4, 0.8]],
            "Yran": [[1.0]], "Yker": None},
    "m=n": {"Xran": np.eye(2), "Xker": None, "Yran": np.eye(2), "Yker": None},
    "m>n": {"Xran": [[1.0]], "Xker": None,
            "Yran": [[0.8, 0.4], [0.4, 0.2]], "Yker": [[0.2, -0.4], [-0.4, 0.8]]},
}


def _shift(ex, mode, P, scale):
    M = ex["X"].shape[1] - 1
    t = (np.arange(M + 1) / M)[None, :, None]
    raw = np.sin(ex["X"]) + t if mode.startswith("X") else np.cos(ex["Y"]) + t
    return scale * raw @ np.array(P).T


def _achieved(shift):
    return float(np.max(np.mean((shift ** 2).sum(axis=-1), axis=0)))


@pytest.mark.parametrize("case", ["m<n", "m=n", "m>n"])
def test_calibration_is_frozen_on_the_first_batch_and_applied_to_the_second(case):
    """With 40 paths per batch and amplitudes 0.05 and 0.2 the scale of a row is eps over the peak of the hand-projected
    field on the calibration stream SeedSequence(seed).spawn(1)[0]; on that batch the shift has norm eps and on the
    scoring stream, whose paths differ, the stored deviation is the departure of the shift from eps."""
    M, n_paths, seed, eps = 2, 40, 3, [0.05, 0.2]
    p = make_case(case)
    tau = p["T"] / M
    cal = simulate_exact(p, M, tau, n_paths, np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0]))
    score = simulate_exact(p, M, tau, n_paths, np.random.default_rng(seed))
    assert not np.allclose(cal["X"], score["X"])
    rows = study.run_case(case, [M], eps, [*DIRECTIONAL_MODES], n_paths, seed)[0]
    for mode in DIRECTIONAL_MODES:
        P = PROJECTORS[case][mode]
        mode_rows = [r for r in rows if r["mode"] == mode]
        assert [r["eps"] for r in mode_rows] == eps
        if P is None:
            assert trivial_direction(mode, p["G"])
            assert all(not r["applicable"] and "calibration_scale" not in r for r in mode_rows)
            continue
        peak = np.sqrt(_achieved(_shift(cal, mode, P, 1.0)))
        for r in mode_rows:
            assert r["applicable"] and np.isclose(r["calibration_scale"], r["eps"] / peak, rtol=1e-10)
            assert np.isclose(_achieved(_shift(cal, mode, P, r["calibration_scale"])), r["eps"] ** 2, rtol=1e-10)
            on_scoring = _achieved(_shift(score, mode, P, r["calibration_scale"]))
            assert not np.isclose(on_scoring, r["eps"] ** 2, rtol=1e-6)
            assert np.isclose(r["calibration_rel_dev"], abs(on_scoring / r["eps"] ** 2 - 1.0), rtol=1e-8)
        assert np.isclose(mode_rows[1]["calibration_scale"] / mode_rows[0]["calibration_scale"], 4.0, rtol=1e-10)


def test_study_records_the_diagnostics_of_the_scored_reference(monkeypatch):
    """Each simulated reference carries a distinguishable iteration count; the study scores the first reference of a grid
    and draws a second one to calibrate, so the recorded count must be the first one's."""
    calls = []
    real = study.simulate_exact

    def tagged(*args, **kwargs):
        ex = real(*args, **kwargs)
        calls.append(100 + len(calls))
        return dict(ex, picard=dict(ex["picard"], iters=calls[-1]))

    monkeypatch.setattr(study, "simulate_exact", tagged)
    _, diag, _ = study.run_case("m<n", [2, 4], [0.1], ["Xran"], 20, 0)
    assert calls == [100, 101, 102, 103]                 # scoring and calibration reference of each grid
    assert [d["picard_iters"] for d in diag] == [100, 102]


def test_directional_mode_requires_a_calibration_scale():
    p = make_case("m<n")
    with pytest.raises(ValueError, match="calibration dir_scale"):
        perturb(_input_one_zero(2, 1), "Xran", 0.1, G=p["G"])


def test_perturb_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="unknown mode 'Uon'"):
        perturb(_input_one_zero(2, 1), "Uon", 0.1)


def test_vector_reference_integrands_are_shared_and_independent_of_the_candidate():
    for case in ("m<n", "m>n"):
        q = make_case(case)
        ex = simulate_exact(q, 2, q["T"] / 2, 3, np.random.default_rng(0))
        for key in ("Z", "U"):
            assert ex[key].strides[0] == 0 and not ex[key].flags.writeable
        reference = {k: ex[k].copy() for k in ("Z", "U")}
        for key, cand in (("Z", perturb(ex, "Z", 0.3)[2]), ("U", perturb(ex, "U", 0.3)[3])):
            assert cand.flags.writeable and not np.shares_memory(cand, ex[key])
            assert not np.array_equal(cand, reference[key])
            assert np.array_equal(ex[key], reference[key])


# ---- entry points -----------------------------------------------------------------------------------------------

TINY = dict(study.PAPER, cases=["m<n"], grids=[2, 4], eps=[0.01, 0.1], modes=["X", "Z", "Yker"], n_paths=60)


@pytest.fixture(scope="module")
def saved_doc(tmp_path_factory):
    d = tmp_path_factory.mktemp("saved")
    study.compute(TINY, d)
    return d / study.RESULT


def test_compute_refuses_an_empty_sweep_and_keeps_the_previous_result(tmp_path):
    out = previous_result(tmp_path / study.RESULT)
    for key in ("cases", "grids", "eps", "modes"):
        with pytest.raises(ValueError, match=f"declares no {key}"):
            study.compute(dict(TINY, **{key: []}), tmp_path)
    assert out.read_bytes() == PREVIOUS


def test_compute_writes_measured_rows_and_labelled_placeholders(saved_doc):
    doc = json.loads(saved_doc.read_text(encoding="utf-8"))
    study.check_design(doc["rows"], TINY["cases"], TINY["grids"], TINY["eps"], TINY["modes"], "tiny")
    placeholders = [r for r in doc["rows"] if not r["applicable"]]
    assert len(doc["rows"]) == 12 and {r["mode"] for r in placeholders} == {"Yker"}
    assert len(placeholders) == 4 and all(r["Epi"] is None for r in placeholders)


def _four_rows(Epi, Dpi):
    return [dict(case="m<n", mode="X", M=8, eps=e, applicable=True, Epi=E, Dpi=D)
            for e, E, D in zip((0.01, 0.02, 0.04, 0.08), Epi, Dpi)]


def test_a_zero_estimator_blocks_an_otherwise_perfect_correlation():
    good = _four_rows([1e-4, 4e-4, 16e-4, 64e-4], [2e-4, 8e-4, 32e-4, 128e-4])
    assert study.case_summary(good, "m<n")["loglog_corr"] == pytest.approx(1.0)
    bad = _four_rows([1e-4, 4e-4, 16e-4, 0.0], [2e-4, 8e-4, 32e-4, 1.5234])
    with pytest.raises(ValueError, match=r"case=m<n, mode=X, M=8, eps=0.08\): Epi = 0 .*undefined"):
        study.case_summary(bad, "m<n")


def test_a_tiny_positive_estimator_and_a_zero_dpi_have_defined_ratios():
    assert np.isclose(study.effectivity(dict(Epi=5e-15, Dpi=5e-14)), 10.0)
    assert study.effectivity(dict(Epi=2.0, Dpi=0.0)) == 0.0
    with pytest.raises(ValueError, match="Epi = 0"):
        study.effectivity(dict(case="m<n", mode="X", M=8, eps=0.08, Epi=0.0, Dpi=0.0))


def test_a_case_with_every_error_zero_has_the_band_zero_zero_and_no_correlation():
    s = study.case_summary(_four_rows([1e-4, 4e-4, 16e-4, 64e-4], [0.0] * 4), "m<n")
    assert (s["D_over_E_min"], s["D_over_E_max"], s["loglog_corr"]) == (0.0, 0.0, None)
    tiny = study.case_summary(_four_rows([1e-301, 4e-301, 16e-301, 64e-301], [2e-301, 8e-301, 32e-301, 128e-301]), "m<n")
    assert (tiny["D_over_E_min"], tiny["D_over_E_max"]) == (2.0, 2.0)


_RUN_CASE = study.run_case


def _compute_with(change, directory, monkeypatch):
    """compute on the tiny run with change(row) replacing each applicable row it simulates; the written result."""
    def changed(*args):
        rows, diag, diagnostics = _RUN_CASE(*args)
        return [change(r) if r["applicable"] else r for r in rows], diag, diagnostics

    monkeypatch.setattr(study, "run_case", changed)
    with open(study.compute(TINY, directory), encoding="utf-8") as fh:
        return json.load(fh)


def _at(cell, **scores):
    """A change that sets scores on the row of (mode, M, eps) cell."""
    return lambda r: dict(r, **scores) if (r["mode"], r["M"], r["eps"]) == cell else r


def test_compute_writes_a_case_with_a_wide_band_and_a_negative_correlation(tmp_path, monkeypatch):
    """The applicable rows of the tiny run get D_pi = 1e-8 / E_pi: their log-log correlation is -1 and their band
    spans several decades, and the study still writes them."""
    doc = _compute_with(lambda r: dict(r, Dpi=1e-8 / r["Epi"]), tmp_path, monkeypatch)
    measured = [r for r in doc["rows"] if r["applicable"]]
    ratios = [r["Dpi"] / r["Epi"] for r in measured]
    assert max(ratios) / min(ratios) > 1e3
    assert study.case_summary(doc["rows"], "m<n")["loglog_corr"] == pytest.approx(-1.0)


def test_a_case_with_every_error_zero_is_refused_and_a_single_zero_error_is_written(tmp_path, monkeypatch):
    """D_pi = 0 in every applicable row of the m<n case: compute refuses with the INSPECT verdict of that case and
    the previous result stays. D_pi = 0 in the one cell (X, 2, 0.01) is written, with a zero lower band edge, and so
    is a case whose positive errors have ratios to the estimators that round to zero."""
    out = previous_result(tmp_path / study.RESULT)
    with pytest.raises(RuntimeError, match=r"INSPECT.*m<n"):
        _compute_with(lambda r: dict(r, Dpi=0.0), tmp_path, monkeypatch)
    assert out.read_bytes() == PREVIOUS
    doc = _compute_with(_at(("X", 2, 0.01), Dpi=0.0), tmp_path, monkeypatch)
    assert study.case_summary(doc["rows"], "m<n")["D_over_E_min"] == 0.0
    # Positive errors whose ratios to the estimators round to zero are errors: the case is written.
    doc = _compute_with(lambda r: dict(r, Epi=1e100, Dpi=1e-300), tmp_path, monkeypatch)
    assert study.case_summary(doc["rows"], "m<n")["D_over_E_max"] == 0.0


def test_an_overflowing_effectivity_is_refused_with_its_cell_and_a_finite_one_of_any_size_is_written(tmp_path,
                                                                                                    monkeypatch):
    """D_pi = 1 over E_pi = 1e-310 in the cell (X, 2, 0.01) overflows: compute names that cell and both scores and
    the previous result stays. D_pi = 1 over E_pi = 1e-300 is the finite effectivity 1e300 and is written."""
    out = previous_result(tmp_path / study.RESULT)
    with pytest.raises(ValueError, match=r"case=m<n, mode=X, M=2, eps=0\.01\): the effectivity Dpi/Epi exceeds .* \(Dpi=1\.0, Epi=1e-310\)"):
        _compute_with(_at(("X", 2, 0.01), Dpi=1.0, Epi=1e-310), tmp_path, monkeypatch)
    assert out.read_bytes() == PREVIOUS
    doc = _compute_with(_at(("X", 2, 0.01), Dpi=1.0, Epi=1e-300), tmp_path, monkeypatch)
    assert study.case_summary(doc["rows"], "m<n")["D_over_E_max"] == pytest.approx(1e300)
