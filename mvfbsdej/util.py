"""Small numerical helpers shared by the models and methods: the unit-horizon check of the rollouts, the scalar
error components, the ratio of two squared quantities and the tolerance of a sum against its total."""
import math

import numpy as np

# The four estimator channels and E_pi_plugin are float64 reductions of the same squared residuals, and the five
# error components are the terms D_pi is the sum of, so each sum agrees with its total up to round-off.
CHANNEL_SUM_RTOL, CHANNEL_SUM_ATOL = 1e-12, 1e-15


def check_unit_horizon(p, N, tau):
    """Raise unless the model's declared horizon p["T"] and the grid horizon N * tau are finite, N * tau equals 1 (the
    normalized-time convention of the rollouts) and the two agree."""
    T = float(p["T"])
    if not math.isfinite(T):
        raise ValueError(f"Model horizon T={p['T']!r} is not finite.")
    grid = N * tau
    if not math.isfinite(grid):
        raise ValueError(f"Grid horizon N*tau={grid:g} is not finite (model T={T!r}).")
    if abs(grid - 1.0) > 1e-9:
        raise ValueError(f"Expected N*tau = 1; got {grid:g} (model T={T!r}).")
    if abs(T - grid) > 1e-9:
        raise ValueError(f"Model T={T!r} differs from grid horizon N*tau={grid:g}.")


def error_components(Xh, Yh, Zh, Uh, Mh_N, ref, nu, tau):
    """The five terms of the scalar tuple error D_pi of a candidate against the reference tuple ref on the same paths:

        D_X = max_i E|Xh_i - X_i|^2,              D_Y = max_i E|Yh_i - Y_i|^2,
        D_Z = sum_i tau E|Zh_i - Z_i|^2,          D_U = sum_i tau nu E|Uh_i - U_i|^2,
        D_M = E|Mh_N - M_N|^2.

    Xh, Yh are (paths, N + 1) and Zh, Uh (paths, N); Mh_N is the candidate's terminal martingale value per path, or
    0.0 for a candidate without one. ref holds X, Y, Z, U of the same shapes and, when the reference has an orthogonal
    martingale, M of shape (paths, N + 1); without "M" the reference martingale is zero. nu is the jump intensity."""
    M_N = ref["M"][:, -1] if "M" in ref else 0.0
    return dict(D_X=float(np.max(np.mean((Xh - ref["X"]) ** 2, 0))),
                D_Y=float(np.max(np.mean((Yh - ref["Y"]) ** 2, 0))),
                D_Z=float(np.sum(tau * np.mean((Zh - ref["Z"]) ** 2, 0))),
                D_U=float(np.sum(tau * nu * np.mean((Uh - ref["U"]) ** 2, 0))),
                D_M=float(np.mean((Mh_N - M_N) ** 2)))


def safe_ratio(num, den):
    """The ratio of two nonnegative quantities: ``num / den`` when ``den > 0`` and ``inf`` when ``num > 0 == den``.
    Raises ValueError on a non-finite or negative input and on ``0 / 0``, which is undefined; a caller with a policy
    for that case applies it before calling."""
    if not (math.isfinite(num) and math.isfinite(den)) or num < 0 or den < 0:
        raise ValueError(
            f"safe_ratio: non-finite or negative input (num={num!r}, den={den!r})")
    if den > 0:
        return num / den
    if num > 0:
        return float("inf")
    raise ValueError("safe_ratio: 0 / 0 is undefined")
