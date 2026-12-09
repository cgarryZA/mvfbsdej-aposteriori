"""Terminal martingale energy, the log-log slope fit, the path remainder and reference refinement on small examples."""
import numpy as np
import pytest

from experiments.linear.continuous import protocol, refinement
from mvfbsdej.linear import model
from mvfbsdej.linear.continuous import coarsen, continuous_error, exact_remainder, path_remainder

P = dict(model.DEFAULT)
TAUS = [1 / 15, 1 / 30, 1 / 60, 1 / 120]


def test_the_candidate_martingale_adds_its_terminal_energy_and_not_its_running_maximum():
    """Two paths, two half-steps, zero reference channels and a constant candidate Z of 2: the error is 4 for an absent
    or zero M. With M paths [0, 4, 1] and [0, -4, -3] the terminal second moment is (1 + 9) / 2 = 5, so the error is 9;
    the running maximum would give 16 + 4."""
    zeros = np.zeros((2, 3))
    fine = dict(X=zeros, Y=zeros, Z=np.zeros((2, 2)), U=np.zeros((2, 2)))
    coarse = dict(X=zeros, Y=zeros, Z=np.full((2, 2), 2.0), U=np.zeros((2, 2)))

    def error(**extra):
        return continuous_error(dict(coarse, **extra), fine, 2, 1, 0.5, 1.0)

    assert error() == pytest.approx(4.0, abs=1e-14)
    assert error(M=zeros) == pytest.approx(4.0, abs=1e-14)
    assert error(M=np.array([[0.0, 4.0, 1.0], [0.0, -4.0, -3.0]])) == pytest.approx(9.0, abs=1e-14)


def test_coarsening_keeps_every_path_total_and_refuses_an_incomplete_block_or_mismatched_arrays():
    """Eight fine increments coarsen to the same row totals at ratios 1, 2 and 4; five increments at ratio 2 leave a
    block of one, and four Brownian against five jump columns would drop a column."""
    dW = np.arange(16.0).reshape(2, 8)
    dNc = dW[::-1] * 3
    for ratio in (1, 2, 4):
        coarse_W, coarse_N = coarsen(dW, dNc, ratio)
        assert coarse_W.shape == (2, 8 // ratio)
        assert np.array_equal(coarse_W.sum(axis=1), dW.sum(axis=1)) and np.array_equal(coarse_N.sum(axis=1), dNc.sum(axis=1))
    assert np.array_equal(coarsen(dW, dNc, 4)[0], [[6, 22], [38, 54]])
    five = np.array([[1.0, 2.0, 3.0, 4.0, 50.0]])
    with pytest.raises(ValueError, match="ratio 2 must be a positive integer dividing the 5 fine increments"):
        coarsen(five, five, 2)
    with pytest.raises(ValueError, match="differ in shape"):
        coarsen(five[:, :4], five, 2)


def test_loglog_slope_fits_the_positive_points_and_reports_the_zero_it_leaves_out():
    """y = 3 tau^2 has slope 2; a zero value has no logarithm and is returned with its spacing."""
    y = [3 * t ** 2 for t in TAUS]
    slope, excluded = protocol.loglog_slope(TAUS[1:], y[1:], "example")
    assert slope == pytest.approx(2.0, abs=1e-12) and excluded == []
    slope, excluded = protocol.loglog_slope(TAUS, [0.0] + y[1:], "example")
    assert slope == pytest.approx(2.0, abs=1e-12) and excluded == [(TAUS[0], 0.0)]


@pytest.mark.parametrize("bad", [-1e-30, float("nan"), float("inf")], ids=["negative", "nan", "inf"])
def test_loglog_slope_rejects_a_negative_or_nonfinite_value_among_good_points(bad):
    y = [3 * t ** 2 for t in TAUS]
    with pytest.raises(ValueError, match="not finite and nonnegative"):
        protocol.loglog_slope(TAUS, [bad] + y[1:], "example")


def test_loglog_slope_needs_three_distinct_usable_spacings():
    with pytest.raises(ValueError, match="three distinct grid spacings"):
        protocol.loglog_slope([TAUS[0], TAUS[0], TAUS[1], TAUS[1]], [1.0, 2.0, 3.0, 4.0], "example")


def test_path_remainder_is_the_interior_maximum_over_the_coarse_cells():
    """Two coarse cells of two steps. In the first cell the first path is at X = 4 and the second at Y = 2 at the interior
    node: ((4-1)^2 + 0 + 0 + 2^2) / 2 = 6.5; the second cell does not move."""
    fine = dict(X=np.array([[1.0, 4, 1, 1, 1], [1, 1, 1, 1, 1]]),
                Y=np.array([[0.0, 0, 0, 0, 0], [0, 2, 0, 0, 0]]),
                Z=np.full((2, 4), 0.25), U=np.full((2, 4), 0.25))
    assert path_remainder(fine, 2, 2) == pytest.approx(6.5, abs=1e-14)


def test_refinement_holds_the_candidates_fixed_and_normalises_by_estimator_plus_exact_remainder():
    grids, levels, n = [2, 4, 8], [8, 16], 20
    rng_a, rng_b = protocol.spawn_streams(0)
    frozen = protocol.calibrate(P, grids, n, rng_a)
    x0, dW, dNc = protocol.draw(P, n, levels[-1], rng_b)
    cands = refinement.fixed_candidates(P, dW, dNc, x0, grids, frozen)
    before = {N: [(c["eps"], c["Epi"], {k: v.copy() for k, v in c["tuple"].items()}) for c in grid]
              for N, grid in cands.items()}
    per_level = {L: refinement.score_level(P, dW, dNc, x0, L, cands, frozen) for L in levels}
    for N, grid in cands.items():
        for cand, (eps, Epi, arrays) in zip(grid, before[N]):
            assert (cand["eps"], cand["Epi"]) == (eps, Epi)
            assert cand["eps"] == frozen[N]["eps"][cand["regime"]]
            for key, arr in arrays.items():
                assert np.array_equal(cand["tuple"][key], arr), key
    for L in levels:
        dW_f, dNc_f = coarsen(dW, dNc, levels[-1] // L)
        fine = model.build_discrete(P, L, P["T"] / L, dW_f, dNc_f, x0)
        for name in refinement.REGIMES:
            scores = []
            for N in grids:
                cand = next(c for c in cands[N] if c["regime"] == name)
                Dc = continuous_error(cand["tuple"], fine, N, L // N, P["T"] / L, P["nu1"])
                scores.append(Dc / (cand["Epi"] + exact_remainder(P, N)))
            assert per_level[L][f"{name}_lo"] == pytest.approx(min(scores), rel=1e-12)
            assert per_level[L][f"{name}_hi"] == pytest.approx(max(scores), rel=1e-12)


def test_worst_band_edge_change_is_the_largest_first_to_last_change_over_edges_and_seeds():
    """The largest change is on a lower edge of the second seed; the middle level and the sign do not matter."""
    levels, keys = [10, 20, 30], refinement.BAND_EDGE_KEYS

    def seed(first, last, middle=9.0):
        return {10: dict.fromkeys(keys, first), 20: dict.fromkeys(keys, middle), 30: dict.fromkeys(keys, last)}

    second = seed(1.0, 1.01)
    second[30]["balanced_lo"] = 0.95
    second[30]["estimator_hi"] = 1.03
    per_seed = {0: seed(1.0, 1.02), 1: second}
    assert refinement.worst_band_edge_change(per_seed, levels, [0, 1], keys) == pytest.approx(0.05, abs=1e-14)


def test_every_candidate_and_reference_solve_sees_the_prescribed_paths_at_its_own_grid_nodes(tmp_path, monkeypatch):
    """Two scoring paths with initial states (-1, 2) and explicit increments on the finest level of 16 cells.
    Brownian values sit at cells (0, 5, 9, 15) and are zero elsewhere; every jump increment is 1 minus 1/16, with
    jumps in cells (1, 11) on the first path and (4, 7, 14) on the second. Whatever the grid (candidate levels 1, 2,
    4; reference levels 4, 8, 16), the Euler solve must start from the prescribed state and its cumulative
    increments at the grid nodes must equal the prescribed finest cumulative increments at the same times."""
    x0 = np.array([-1.0, 2.0])
    dW = np.zeros((2, 16))
    dW[0, [0, 5, 9, 15]] = [0.25, -0.5, 0.75, 0.5]
    dW[1, [0, 5, 9, 15]] = [-0.5, 0.25, 0.5, -0.25]
    dNc = np.full((2, 16), -1 / 16)
    dNc[0, [1, 11]] += 1.0
    dNc[1, [4, 7, 14]] += 1.0
    settings = dict(levels=[4, 8, 16], coarse=[1, 2, 4], n_paths=2, n_calibration_paths=8, seeds=[0])
    seen = []
    real = refinement.build_discrete

    def spy(p, N, tau, dW_, dNc_, x0_):
        seen.append((N, np.array(dW_), np.array(dNc_), np.array(x0_)))
        return real(p, N, tau, dW_, dNc_, x0_)

    monkeypatch.setattr(refinement, "draw", lambda p, n, steps, rng: (x0, dW, dNc))
    monkeypatch.setattr(refinement, "build_discrete", spy)
    refinement.compute(settings, str(tmp_path))

    assert {N for N, *_ in seen} == {1, 2, 4, 8, 16}
    for N, dW_, dNc_, x0_ in seen:
        step = 16 // N
        np.testing.assert_array_equal(x0_, x0)
        for got, finest in ((dW_, dW), (dNc_, dNc)):
            nodes = np.cumsum(finest, axis=1)[:, step - 1::step]
            np.testing.assert_allclose(np.cumsum(got, axis=1), nodes, atol=1e-14, err_msg=f"grid {N}")
    level4 = next(dNc_ for N, _, dNc_, _ in seen if N == 4)
    np.testing.assert_allclose(level4, [[0.75, -0.25, 0.75, -0.25], [-0.25, 1.75, -0.25, 0.75]], atol=1e-14)
