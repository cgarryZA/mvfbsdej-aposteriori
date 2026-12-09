"""The effectivity summary of a linear validation sweep on small worked rows: a tiny positive pair (E = 5e-15,
D = 5e-14) still contributes D/E = 10 to the range, a zero true error contributes zero to it, and a zero estimator makes
the ratio undefined."""
import numpy as np
import pytest

from experiments.common import results_io
from experiments.linear import discrete
from tests.helpers import PREVIOUS, previous_result

MODES = "MXYZ"


def _rows(pairs):
    """One cell per (E, D, R) triple, on the grid 20 at amplitude 0.1 with a distinct mode each."""
    return [dict(N=20, mode=m, eps=0.1, Epi=E, Dpi=D, Rpi=R) for m, (E, D, R) in zip(MODES, pairs)]


POSITIVE = [(1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (3.0, 3.0, 3.0)]


def test_a_tiny_positive_pair_sets_the_maximum_of_the_effectivity_range():
    s = discrete.summarise(_rows(POSITIVE + [(5e-15, 5e-14, 5e-15)]), [20])
    assert s["D_over_E_max"] == 10.0 and s["D_over_E_min"] == 1.0
    assert s["n_cells"] == 4 and s["log_corr_excluded_cells"] == []


def _write_sweep(rows, directory, monkeypatch):
    """compute on one sweep of the grid 20 whose simulated rows are rows; the path it wrote."""
    monkeypatch.setattr(discrete, "run_sweep", lambda *a, **k: dict(rows=rows, grids=[20]))
    settings = dict(eps=[0.1], modes=list(MODES), n_paths=1, runs={"run.json": dict(grids=[20], seed=0)})
    return discrete.compute(settings, directory)[0]


def test_zero_true_error_contributes_zero_is_left_out_of_the_correlation_and_is_written(tmp_path, monkeypatch):
    """Three cells with D = E and one with D = 0 < E = 4: the band is [0, 1], the zero cell is the one cell left out
    of the log-log correlation of the other three, and the sweep passes its local bridge and is written."""
    rows = _rows(POSITIVE + [(4.0, 0.0, 4.0)])
    s = discrete.summarise(rows, [20])
    assert s["D_over_E_min"] == 0.0 and s["D_over_E_max"] == 1.0
    assert s["log_corr_excluded_cells"] == [[20, "Z", 0.1]]
    assert s["loglog_corr_E_vs_D"] == pytest.approx(1.0)
    assert s["verdict"].startswith("PASS")
    assert results_io.read_json(_write_sweep(rows, tmp_path, monkeypatch))["rows"] == rows


def test_local_bridge_below_its_threshold_is_reported_unrounded_and_writes_nothing(tmp_path, monkeypatch):
    """R/E = 0.98999 in one cell and 1 in the others: the verdict reports that minimum unrounded and the sweep is
    not written; with fewer than three positive pairs the correlation is undefined, which alone does not stop it."""
    rows = _rows([(1.0, 1.0, 0.98999), (2.0, 2.0, 2.0), (3.0, 3.0, 3.0)])
    s = discrete.summarise(rows, [20])
    assert s["verdict"].startswith("INSPECT") and repr(0.98999) in s["verdict"]
    with pytest.raises(RuntimeError, match="local-bridge"):
        _write_sweep(rows, tmp_path, monkeypatch)
    assert not (tmp_path / "run.json").exists()
    few = _rows([(1.0, 1.0, 1.0), (2.0, 0.0, 2.0), (3.0, 0.0, 3.0)])
    assert discrete.summarise(few, [20])["loglog_corr_E_vs_D"] is None
    assert results_io.read_json(_write_sweep(few, tmp_path, monkeypatch))["rows"] == few


def test_zero_estimator_makes_the_ratio_undefined_and_names_its_cell():
    with pytest.raises(ValueError, match=r"Epi = 0 at .*20, 'Z', 0\.1"):
        discrete.summarise(_rows(POSITIVE + [(0.0, 1.0, 1.0)]), [20])


def test_summary_keeps_ratios_at_tiny_scales_and_reports_a_wide_band_and_a_negative_correlation():
    """Scaling both scores by 1e-301 keeps the band [1/4, 1] and the local-bridge ratios. A band from 1e-15 to 1e-12
    and a log-log correlation of -1 are reported as measured, and both sweeps are PASS."""
    pairs = [(1.0, 0.25), (2.0, 2.0), (4.0, 4.0)]
    for scale in (1.0, 1e-301):
        s = discrete.summarise(_rows([(E * scale, D * scale, E * scale) for E, D in pairs]), [20])
        assert (s["D_over_E_min"], s["D_over_E_max"]) == (0.25, 1.0)
        assert s["R_over_E_min"] == 1.0 and s["martingale_max_dev"] == 0.75
    wide = discrete.summarise(_rows([(1.0, 1e-15, 1.0), (10.0, 1e-13, 10.0), (100.0, 1e-10, 100.0)]), [20])
    assert (wide["D_over_E_min"], wide["D_over_E_max"]) == pytest.approx((1e-15, 1e-12))
    anti = discrete.summarise(_rows([(1.0, 4.0, 1.0), (2.0, 2.0, 2.0), (4.0, 1.0, 4.0)]), [20])
    assert anti["loglog_corr_E_vs_D"] == pytest.approx(-1.0) and (anti["D_over_E_min"], anti["D_over_E_max"]) == (0.25, 4.0)
    for s in (wide, anti):
        assert all(c[3] for c in s["conditions"]) and s["verdict"].startswith("PASS")


def test_martingale_deviation_is_measured_under_the_oracle_law_only():
    """One martingale row with D/E = 1/4 and two ordinary rows with D/E = 1: the measured range is [1/4, 1] and the
    martingale deviation is 3/4 under the oracle law, absent under the particle law."""
    rows = _rows([(1.0, 0.25, 1.0), (2.0, 2.0, 2.0), (3.0, 3.0, 3.0)])
    oracle, particle = discrete.summarise(rows, [20]), discrete.summarise(rows, [20], oracle_law=False)
    for s in (oracle, particle):
        assert (s["D_over_E_min"], s["D_over_E_max"]) == (0.25, 1.0)
    assert oracle["martingale_max_dev"] == 0.75 and particle["martingale_max_dev"] is None


def test_the_martingale_only_candidate_scores_its_terminal_second_moment_against_its_running_maximum():
    """On the exact zero linear tuple with two paths and two steps, the martingale paths (0, 2, 1) and (0, -2, -1) have
    terminal second moment D = 1 and running maximum E = 4; the paths (0, 1, 2) and (0, -1, -2) peak at the end,
    D = E = 4."""
    from mvfbsdej.linear import model
    p, N = dict(model.DEFAULT), 2
    tau = p["T"] / N
    ex = model.build_discrete(p, N, tau, np.zeros((2, N)), np.zeros((2, N)), np.zeros(2))
    X, Y, Z, U = ex["X"], ex["Y"], ex["Z"], ex["U"]
    # The deterministic integrands are shared by all paths; a dense copy per path would cost 1.024 GB at 200,000 paths
    # and 320 steps.
    assert all(np.shares_memory(a[0], a[1]) for a in (Z, U))
    for path, want in (([0.0, 2.0, 1.0], (1.0, 4.0)), ([0.0, 1.0, 2.0], (4.0, 4.0))):
        M = np.array([path, [-v for v in path]])
        assert (model.true_error(p, ex, X, Y, Z, U, M, N, tau),
                model.estimators(p, ex, X, Y, Z, U, M, N, tau)[0]) == want


def test_safe_ratio_is_infinite_for_a_positive_numerator_over_zero_and_refuses_zero_over_zero():
    from mvfbsdej.util import safe_ratio
    assert safe_ratio(1e-301, 0.0) == float("inf")
    with pytest.raises(ValueError, match="0 / 0"):
        safe_ratio(0.0, 0.0)


def test_the_settings_of_each_run_reach_the_calculation_and_are_the_ones_recorded(tmp_path, monkeypatch):
    """16 paths, grid 2, amplitudes 0.5, 1 and 2, mode Z. A base run (seed 3, oracle law) and a changed run (seed 11,
    particle law, sig0 = 0.75) each record the seed, law, sig0, paths, grid and amplitudes that the real calculation
    received, so an override that is recorded but ignored by the calculation fails."""
    used = {}

    def watch(module, name):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, **k: used.setdefault(name, []).append((a, k)) or real(*a, **k))
    for name in ("simulate_exact", "estimators", "perturb"):
        watch(discrete, name)
    watch(np.random, "default_rng")
    for seed, params, particle_law in ((3, {}, False), (11, dict(sig0=0.75), True)):
        used.clear()
        run = dict(grids=[2], seed=seed, params=params, particle_law=particle_law)
        settings = dict(eps=[0.5, 1.0, 2.0], modes=["Z"], n_paths=16, runs={"run.json": run})
        doc = results_io.read_json(discrete.compute(settings, tmp_path / str(seed))[0])
        sig0 = params.get("sig0", 0.5)
        assert (doc["seed"], doc["params"]["sig0"], doc["estimator_law_mode"]) == (
            seed, sig0, "particle" if particle_law else "oracle_control_variate")
        assert (doc["grids"], doc["eps"], doc["n_paths"]) == ([2], [0.5, 1.0, 2.0], 16)
        assert [a[0] for a, _ in used["default_rng"]] == [seed]
        (args, _), = used["simulate_exact"]
        assert (args[0]["sig0"], args[1], args[3]) == (sig0, 2, 16)
        assert [a[2] for a, _ in used["perturb"]] == [0.5, 1.0, 2.0]
        assert [k.get("particle_law", False) for _, k in used["estimators"]] == [particle_law] * 4


def test_an_overflowing_effectivity_names_its_cell_and_keeps_the_previous_result(tmp_path, monkeypatch):
    """D = 1 over E = R = 1e-310 overflows: the writer names the cell and both scores and the previous result stays.
    D = 1 over E = R = 1e-300 is the finite effectivity 1e300 and is written."""
    previous = previous_result(tmp_path / "run.json")
    with pytest.raises(ValueError, match=r"N=20, mode=Z, eps=0\.1\): the effectivity Dpi/Epi exceeds .* \(Dpi=1\.0, Epi=1e-310\)"):
        _write_sweep(_rows(POSITIVE + [(1e-310, 1.0, 1e-310)]), tmp_path, monkeypatch)
    assert previous.read_bytes() == PREVIOUS
    doc = results_io.read_json(_write_sweep(_rows(POSITIVE + [(1e-300, 1.0, 1e-300)]), tmp_path, monkeypatch))
    assert discrete.summarise(doc["rows"], [20])["D_over_E_max"] == pytest.approx(1e300)
