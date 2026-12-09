"""Tests of the exact infinite-activity NIG benchmark and its study module."""
import itertools
import json

import numpy as np
import pytest

from experiments.marks import nig as study
from mvfbsdej.marks import nig
from tests.helpers import PREVIOUS, feature_mark_engine_epi, previous_result


def test_exact_tuple_is_exact_through_the_benchmark_and_the_bundled_estimator():
    """One exact tuple on eight paths and four steps has E_pi at round-off through both scorers."""
    p, N = dict(nig.DEFAULT, alpha=2.0, delta=3.0, T=0.5), 4
    tau = p["T"] / N
    ex = nig.simulate_exact(p, N, tau, 8, np.random.default_rng(6))
    Uc = np.broadcast_to(ex["ucoef"][None, :, :], (8, N, nig.J))
    assert nig.estimators(p, ex, ex["X"], ex["Y"], ex["Z"], Uc, np.zeros((8, N + 1)), N, tau)["Epi"] < 1e-30
    assert feature_mark_engine_epi(p, ex, nig.CHI, N, tau) < 1e-30


def test_mark_types_are_independent_with_the_nig_characteristic_function():
    """alpha = 2, delta = 3, step 1/8, frequency 4: each marginal has characteristic function
    exp(step delta (alpha - sqrt(alpha^2 + u^2))) = 0.395719 and each pairwise sum its square 0.156594. Sharing the
    first pair's clock keeps the marginals and zero covariance but gives that pair exp(-1.5) = 0.223130, a gap of 0.0665. The tolerance
    5/sqrt(n) = 0.039 is five times the upper bound on the standard error of each sine or cosine average."""
    p, tau, u, n = dict(nig.DEFAULT, alpha=2.0, delta=3.0), 1 / 8, 4.0, 16384
    S = nig.draw_features(np.random.default_rng(6), p, tau, n, 1)[:, 0, :]
    phi = np.exp(tau * p["delta"] * (p["alpha"] - np.sqrt(p["alpha"] ** 2 + u ** 2)))
    assert phi == pytest.approx(0.395719, abs=1e-6) and phi ** 2 == pytest.approx(0.156594, abs=1e-6)
    tol = 5 / np.sqrt(n)
    marginal = [abs(np.exp(1j * u * S[:, j]).mean() - phi) for j in range(nig.J)]
    pairs = [abs(np.exp(1j * u * (S[:, j] + S[:, k])).mean() - phi ** 2)
             for j, k in itertools.combinations(range(nig.J), 2)]
    assert len(pairs) == 6 and max(marginal + pairs) < tol


def test_u_directions_are_unit_orthogonal_and_the_all_mode_perturbs_the_drive_only():
    """On a tiny tuple Uon moves U along chi, Uoff along the fourth type, both unit length and orthogonal; mode all
    moves U along chi alone. Each U-only direction at amplitude 1/4 has squared error
    T (delta/alpha) (1/4)^2 = 3/64 at alpha = 2, delta = 3, T = 1/2."""
    p, N, eps = dict(nig.DEFAULT, alpha=2.0, delta=3.0, T=0.5), 4, 0.25
    tau = p["T"] / N
    ex = nig.simulate_exact(p, N, tau, 8, np.random.default_rng(6))
    cand = {m: nig.perturb(ex, m, eps, N, tau) for m in ("Uon", "Uoff", "all")}
    dU = {m: c[3] - ex["ucoef"][None] for m, c in cand.items()}
    on, off = dU["Uon"] / eps, dU["Uoff"] / eps
    np.testing.assert_allclose(np.linalg.norm(on, axis=2), 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(off, axis=2), 1.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.sum(on * off, axis=2), 0.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(dU["all"], dU["Uon"], rtol=0, atol=1e-15)
    for m in ("Uon", "Uoff"):
        assert nig.true_error(p, ex, *cand[m], N, tau) == pytest.approx(3 / 64, rel=1e-12)


def test_perturb_rejects_the_mistyped_mode_U():
    p, N, tau = dict(nig.DEFAULT), 4, 0.25
    ex = nig.simulate_exact(p, N, tau, 8, np.random.default_rng(5))
    with pytest.raises(ValueError, match="unknown mode 'U'"):
        nig.perturb(ex, "U", 0.1, N, tau)


TINY = dict(study.PAPER, grids=[2], modes=["Uoff"], amps=[1 / 8, 1 / 4, 1 / 2, 1], n_paths=8)


def test_the_real_study_writes_its_cells_and_the_grid_of_the_exactness_record(tmp_path):
    with open(study.compute(TINY, tmp_path), encoding="utf-8") as fh:
        doc = json.load(fh)
    assert [(r["N"], r["mode"], r["amp"]) for r in doc["rows"]] == [(2, "Uoff", a) for a in TINY["amps"]]
    assert [e["N"] for e in doc["exactness"]] == [2]
    assert doc["exactness"][0]["exact_floor"] < 1e-30
    # The perturbation is linear in amp on common draws, so both squared scores are amp^2 times a positive constant.
    first = doc["rows"][0]
    assert first["Epi"] > 0 and first["Dpi"] > 0
    for r in doc["rows"]:
        scale = (r["amp"] / first["amp"]) ** 2
        assert r["Epi"] == pytest.approx(scale * first["Epi"], rel=1e-10)
        assert r["Dpi"] == pytest.approx(scale * first["Dpi"], rel=1e-10)


ANTI_CORRELATED = [dict(N=8, tau=0.125, mode="X", amp=a, Epi=e, Dpi=d) for a, e, d in zip(
    study.PAPER["amps"], [1e-4, 1e-3, 1e-2, 1e-1], [1e-1, 1e-2, 1e-3, 1e-4])]
EXACTNESS = [dict(N=8, exact_floor=0.0)]


def test_a_zero_effectivity_names_its_condition_and_leaves_the_last_result_in_place(tmp_path, monkeypatch):
    """Finite ratios of which one is zero: the study raises the failed condition with its observed value and
    requirement, and the result already at the output path is untouched."""
    last = previous_result(tmp_path / study.RESULT)
    rows = [dict(r, Dpi=0.0) if i == 0 else r for i, r in enumerate(ANTI_CORRELATED)]
    monkeypatch.setattr(study, "band_study", lambda *args: (rows, EXACTNESS))
    with pytest.raises(RuntimeError, match=r"wrote no result: min D/E = 0\.0, required > 0"):
        study.compute(dict(study.PAPER, grids=[8], n_paths=10), tmp_path)
    assert last.read_bytes() == PREVIOUS


def test_a_wide_band_and_a_negative_correlation_are_written(tmp_path, monkeypatch):
    """Four positive pairs with ratios from 1e-3 to 1e3, and four with log-log correlation -1: each is written."""
    wide = [dict(r, Dpi=r["Epi"] * k) for r, k in zip(ANTI_CORRELATED, (1e-3, 1.0, 1.0, 1e3))]
    for rows in (wide, ANTI_CORRELATED):
        monkeypatch.setattr(study, "band_study", lambda *args: (rows, EXACTNESS))
        with open(study.compute(dict(study.PAPER, grids=[8], n_paths=10), tmp_path), encoding="utf-8") as fh:
            doc = json.load(fh)
        assert doc["rows"] == rows


BAD_ROW = r"row \(grid 2, mode Uoff, amp 1\): Epi=-0\.\d+ not finite and nonnegative"


def test_a_negative_estimator_is_refused_by_the_producer_and_leaves_the_last_result(tmp_path, monkeypatch):
    """The four Uoff rows of a tiny run with only the last estimator negated: the three remaining rows have log
    correlation one, but the run raises naming the row and leaves the result already at the output path."""
    last = previous_result(tmp_path / study.RESULT)
    rows, exactness = study.band_study(dict(nig.DEFAULT), TINY["grids"], TINY["amps"], TINY["modes"], 8, TINY["seed"])
    assert len(rows) == 4
    rows[-1]["Epi"] = -rows[-1]["Epi"]
    monkeypatch.setattr(study, "band_study", lambda *args: (rows, exactness))
    with pytest.raises(ValueError, match=BAD_ROW):
        study.compute(TINY, tmp_path)
    assert last.read_bytes() == PREVIOUS


def test_a_zero_over_zero_row_is_left_out_and_a_positive_error_with_zero_estimator_is_refused():
    rows = [dict(r) for r in ANTI_CORRELATED]
    assert study.positive_rows(rows + [dict(rows[0], amp=2.0, Epi=0.0, Dpi=0.0)]) == rows
    bad = dict(rows[0], N=2, mode="Uoff", amp=1.0, Epi=0.0, Dpi=0.5)
    with pytest.raises(ValueError, match=r"cell \(N=2, mode=Uoff, amp=1.0\): Epi = 0 \(Dpi = 0.5\)"):
        study.positive_rows(rows + [bad])


def test_the_sweep_refuses_an_exact_tuple_above_the_round_off_threshold_before_any_cell(monkeypatch):
    """The NIG study runs its sweep with exact_tol=1e-18: an exact tuple scoring above it stops the sweep at that grid
    before any perturbed cell is scored."""
    from experiments.marks.sweep import sweep
    real = nig.estimators
    monkeypatch.setattr(nig, "estimators", lambda *a, **k: dict(real(*a, **k), Epi=1e-12))
    cells = sweep(nig, dict(nig.DEFAULT), [2], ["X"], [0.1], 16, 0, exact_tol=1e-18)
    with pytest.raises(RuntimeError, match=r"exactness check failed at N=2: Epi=1\.000e-12"):
        next(cells)
