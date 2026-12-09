"""The exact tuple of each rank case of mvfbsdej.vector scores zero, and a perturbation of it does not."""
import numpy as np
import pytest

from mvfbsdej.vector import true_error, estimators, make_case, perturb, simulate_exact

M, N_PATHS = 8, 64


@pytest.mark.parametrize("case", ["m<n", "m=n", "m>n"])
def test_exact_tuple_scores_zero_and_a_perturbed_one_scores_positive(case):
    """Against the exact mean path the residuals of the exact tuple are float64 round-off: E_pi is about 1e-31 for
    states of order one, so 1e-28 leaves a wide margin and is still far below any perturbed score (order 1e-2)."""
    p = make_case(case)
    tau = p["T"] / M
    ex = simulate_exact(p, M, tau, N_PATHS, np.random.default_rng(7))
    assert ex["X"].shape == (N_PATHS, M + 1, p["n"]) and ex["Y"].shape == (N_PATHS, M + 1, p["m"])
    zero_M = np.zeros((N_PATHS, M + 1, p["m"]))
    exact = (ex["X"], ex["Y"], ex["Z"], ex["U"], zero_M)
    Epi, _ = estimators(p, ex, *exact, M, tau, mhat=ex["mm"])
    assert Epi < 1e-28
    assert true_error(p, ex, *exact, M, tau) == 0.0

    cand = perturb(ex, "X", 0.1)
    Epi_h, _ = estimators(p, ex, *cand, M, tau, mhat=ex["mm"])
    assert true_error(p, ex, *cand, M, tau) > 1e-4
    assert Epi_h > 1e-4


def test_every_mode_of_the_paper_study_perturbs_the_tuple():
    """Each mode the vector study sweeps is accepted by perturb and moves the tuple; mode "M" perturbs only the
    martingale component, which the exact tuple holds at zero."""
    from experiments import vector as study
    from mvfbsdej.vector import DIRECTIONAL_MODES, directional_peak, trivial_direction

    for case in ("m<n", "m>n"):
        p = make_case(case)
        G = p["G"]
        tau = p["T"] / M
        ex = simulate_exact(p, M, tau, N_PATHS, np.random.default_rng(7))
        exact = (ex["X"], ex["Y"], ex["Z"], ex["U"], np.zeros_like(ex["Y"]))
        for mode in study.PAPER["modes"]:
            if trivial_direction(mode, G):
                continue
            scale = 0.1 / directional_peak(ex, mode, G) if mode in DIRECTIONAL_MODES else None
            cand = perturb(ex, mode, 0.1, G=G, dir_scale=scale)
            moved = [not np.allclose(c, e, rtol=0, atol=1e-12) for c, e in zip(cand, exact)]
            assert any(moved), (case, mode)
            if mode == "M":
                assert moved == [False, False, False, False, True]
