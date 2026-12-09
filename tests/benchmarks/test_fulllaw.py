"""The full-law reference stores Z and U once and a candidate never writes into it; its Picard solve stops on the
equation residual, the estimator scores a worked one-step tuple, and the study records each grid's own solve."""
from pathlib import Path
import json

import numpy as np
import pytest

from experiments import fulllaw as fulllaw_study
from mvfbsdej import fulllaw
from experiments.common.rowchecks import cell_rows

# One step of length 1: base coefficients except these. The recurrences give m[1] = C[0] = 5/16 and C[1] = 0, A = 1,
# Z = U = 1/4 (sigma = h = 1/4), so the exact tuple has X_1 = 5/16 + dN/4 on a path started at 1/2.
ONE_STEP = dict(fulllaw.DEFAULT, x0_mean=0.5, lamX=0.25, lamY=0.5, lamZ=0.125, lamU=0.125, nu1=2.0)


def test_full_law_reference_integrands_are_shared_and_independent_of_the_candidate():
    p = dict(fulllaw.DEFAULT)
    ex = fulllaw.simulate_exact(p, 2, p["T"] / 2, 3, np.random.default_rng(0))
    for key in ("Zp", "Up"):
        assert np.shares_memory(ex[key], ex[key[0]]) and not ex[key].flags.writeable
    reference = {k: ex[k].copy() for k in ("Zp", "Up")}
    Zh, Uh = fulllaw.perturb(ex, "Z", 0.3)[2], fulllaw.perturb(ex, "U", 0.3)[3]
    for key, cand in (("Zp", Zh), ("Up", Uh)):
        assert cand.flags.writeable and not np.shares_memory(cand, ex[key])
        assert not np.array_equal(cand, reference[key])
        assert np.array_equal(ex[key], reference[key])


def _rows(pairs):
    return [dict(M=2, mode=m, eps=0.1, Epi=E, Dpi=D) for m, (E, D) in zip("XYZ", pairs)]


def test_summary_keeps_ratios_at_tiny_scales_and_accepts_a_wide_band_and_a_negative_correlation():
    pairs = [(1.0, 0.25), (2.0, 2.0), (4.0, 4.0)]
    for scale in (1.0, 1e-301):
        s = fulllaw_study.summarise(_rows([(E * scale, D * scale) for E, D in pairs]), ["X", "Y", "Z"])
        assert (s["D_over_E_min"], s["D_over_E_max"]) == (0.25, 1.0)
        assert (s["per_mode"]["X"]["D_over_E_min"], s["per_mode"]["X"]["D_over_E_max"]) == (0.25, 0.25)
    wide = fulllaw_study.summarise(_rows([(1.0, 1e-15), (10.0, 1e-13), (100.0, 1e-10)]), ["X", "Y", "Z"])
    assert (wide["D_over_E_min"], wide["D_over_E_max"]) == pytest.approx((1e-15, 1e-12))
    anti = fulllaw_study.summarise(_rows([(1.0, 4.0), (2.0, 2.0), (4.0, 1.0)]), ["X", "Y", "Z"])
    assert anti["loglog_corr"] == pytest.approx(-1.0)
    for s in (wide, anti):
        assert all(c[3] for c in s["conditions"])


def test_solver_stops_on_the_equation_residual(monkeypatch):
    """The first sweep moves the iterate by 5/16 but already solves the equations, so a one-sweep budget succeeds; a
    solver that waits for successive iterates to agree needs a second sweep."""
    monkeypatch.setattr(fulllaw, "PICARD_MAX_ITERS", 1)
    A, m, C, _, _, Z, U, diag = fulllaw.solve_deterministic(ONE_STEP, 1, 1.0)
    assert (m[1], C[0], C[1]) == (5 / 16, 5 / 16, 0.0)
    assert diag["eq_resid"] == 0.0 and diag["iter_change"] == 5 / 16
    m[1] += 1 / 8
    assert fulllaw.eq_resid(ONE_STEP, 1, 1.0, A, m, C, Z, U) == pytest.approx(1 / 8, rel=1e-12)


def _one_step_reference():
    """Two paths from 1/2 with zero Brownian increments and compensated jumps -1 and +1, written out by hand."""
    X = np.array([[0.5, 5 / 16 - 1 / 4], [0.5, 5 / 16 + 1 / 4]])
    Y = X + np.array([5 / 16, 0.0])               # Y = A X + C with A = 1
    return dict(A=np.ones(2), m=np.array([0.5, 5 / 16]), C=np.array([5 / 16, 0.0]), Z=np.array([0.25]),
                U=np.array([0.25]), X=X, Y=Y, Zp=np.full((2, 1), 0.25), Up=np.full((2, 1), 0.25),
                dW=np.zeros((2, 1)), dNc=np.array([[-1.0], [1.0]]))


def test_estimator_scores_the_worked_one_step_tuple():
    ex = _one_step_reference()
    means = tuple(ex[k].mean(0) for k in ("X", "Y", "Zp", "Up"))
    zero = np.zeros((2, 2))
    assert fulllaw.estim_and_Dpi(ONE_STEP, ex, means, ex["X"], ex["Y"], ex["Zp"], ex["Up"], zero, 1, 1.0) == (0.0, 0.0)
    Epi, Dpi = fulllaw.estim_and_Dpi(ONE_STEP, ex, means, ex["X"], ex["Y"], ex["Zp"], ex["Up"] + 0.25, zero, 1, 1.0)
    assert (Dpi, Epi) == pytest.approx((1 / 8, 33 / 256), rel=1e-12)


def test_study_records_each_grid_with_its_own_solve(tmp_path):
    grids, modes, eps = [2, 4], ["M"], [1e-2, 1e-1, 3e-1]
    settings = dict(fulllaw_study.PAPER, grids=grids, eps=eps, modes=modes, n_paths=8)
    doc = json.loads(Path(fulllaw_study.compute(settings, tmp_path)).read_text(encoding="utf-8"))
    cells = [(M, mode, e) for M in grids for mode in modes for e in eps]
    cell_rows(doc["rows"], lambda r: (r["M"], r["mode"], r["eps"]), cells, "study rows")
    assert [d["M"] for d in doc["exactness"]] == grids
    for d in doc["exactness"]:
        own = fulllaw.solve_deterministic(fulllaw.DEFAULT, d["M"], fulllaw.DEFAULT["T"] / d["M"])[-1]
        assert (d["picard_eq_resid"], d["picard_iters"], d["picard_iter_change"]) == (
            own["eq_resid"], own["iters"], own["iter_change"])
    assert doc["exactness"][0]["picard_eq_resid"] != doc["exactness"][1]["picard_eq_resid"]


def test_summary_leaves_out_a_zero_over_zero_row_and_refuses_a_positive_error_with_zero_estimator():
    rows = [dict(M=2, mode="X", eps=e, Epi=E, Dpi=D) for e, (E, D) in zip((0.1, 0.2, 0.3), [(1.0, 0.25), (2.0, 2.0), (4.0, 8.0)])]
    s = fulllaw_study.summarise(rows + [dict(M=2, mode="X", eps=0.4, Epi=0.0, Dpi=0.0)], ["X"])
    assert (s["D_over_E_min"], s["D_over_E_max"], s["per_mode"]["X"]["n"]) == (0.25, 2.0, 3)
    with pytest.raises(ValueError, match=r"cell \(M=4, mode=Z, eps=0.3\): Epi = 0 \(Dpi = 0.5\)"):
        fulllaw_study.summarise(rows + [dict(M=4, mode="Z", eps=0.3, Epi=0.0, Dpi=0.5)], ["X", "Z"])


def test_summary_rejects_a_negative_estimator_naming_its_row():
    rows = [dict(M=2, mode="X", eps=0.1, Epi=1.0, Dpi=1.0), dict(M=4, mode="Z", eps=0.3, Epi=-1.0, Dpi=1.0)]
    with pytest.raises(ValueError, match=r"row \(M 4, mode Z, eps 0.3\): Epi=-1"):
        fulllaw_study.summarise(rows, ["X", "Z"])
