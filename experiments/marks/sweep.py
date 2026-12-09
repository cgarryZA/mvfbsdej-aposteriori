"""The grid sweep shared by the feature-mark studies: the exact tuple and each perturbation of it scored on every grid."""
import numpy as np

from ..common import rowchecks


def effectivity(row):
    """The effectivity D_pi/E_pi of a band row of a mark study, with ValueError naming its grid, mode and
    amplitude."""
    return rowchecks.row_effectivity(row, "N", "mode", "eps")


def sweep(bench, p, grids, modes, amps, n_paths, seed, *, exact_tol=None, **simulate_kw):
    """Score the exact tuple and each (mode, amplitude) perturbation of it on every grid, one draw per grid from
    default_rng(seed).

    Args:
        bench: benchmark module providing J, simulate_exact, perturb, estimators and true_error.
        exact_tol: when given, raise RuntimeError unless the exact tuple's E_pi is below it.
        simulate_kw: passed to bench.simulate_exact.

    Yields:
        (N, tau, Epi_exact, cells) per grid, cells a list of (mode, amp, estimator dict, D_pi) in modes x amps order.
    """
    for N in grids:
        tau = p["T"] / N
        ex = bench.simulate_exact(p, N, tau, n_paths, np.random.default_rng(seed), **simulate_kw)
        n = ex["X"].shape[0]
        Uc0 = np.broadcast_to(ex["ucoef"][None, :, :], (n, N, bench.J))
        E0 = bench.estimators(p, ex, ex["X"], ex["Y"], ex["Z"], Uc0,
                              np.zeros((n, N + 1)), N, tau)["Epi"]
        if exact_tol is not None and not E0 < exact_tol:
            raise RuntimeError(f"exactness check failed at N={N}: Epi={E0:.3e}")
        cells = []
        for mode in modes:
            for amp in amps:
                cand = bench.perturb(ex, mode, amp, N, tau)
                cells.append((mode, amp, bench.estimators(p, ex, *cand, N, tau),
                              bench.true_error(p, ex, *cand, N, tau)))
        del ex, Uc0
        yield N, tau, E0, cells
