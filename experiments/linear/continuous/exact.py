"""Exact population error and remainder of the exact discrete tuple in the continuous-time comparison.

Deterministic: evaluates exact second moments on the base scalar benchmark. ``compute(PAPER, results_dir)``
writes linear/continuous/exact.json.
"""
import math
import os

import numpy as np

from .protocol import COARSE_GRIDS
from ...common import results_io
from mvfbsdej.linear import model
from mvfbsdej.linear.continuous import exact_unperturbed_row

RESULT = "linear/continuous/exact.json"
PAPER = {"coarse": list(COARSE_GRIDS)}


def summarise(rows):
    """The log-log slopes of the exact error and remainder against tau, and the band of their ratio, over rows."""
    taus = np.array([r["tau"] for r in rows])
    slope = {key: (float(np.polyfit(np.log(taus), np.log([r[key] for r in rows]), 1)[0])
                   if len(rows) > 1 else None)
             for key in ("Dc_population", "R_population")}
    ratios = [r["Dc_over_R_population"] for r in rows]
    return dict(slope_Dc_vs_tau=slope["Dc_population"],
                slope_R_vs_tau=slope["R_population"],
                Dc_over_R_band=[min(ratios), max(ratios)])


def build_payload(coarse):
    """The exact rows on the grids `coarse`."""
    if not coarse or any(isinstance(N, bool) or not isinstance(N, int) or N < 1 for N in coarse):
        raise ValueError(f"grids must be positive integers, got {coarse}")
    if len(set(coarse)) != len(coarse):
        raise ValueError(f"duplicate grids in {coarse}")
    params = dict(model.DEFAULT)
    rows = [exact_unperturbed_row(params, N) for N in coarse]
    for r in rows:
        if not all(math.isfinite(v) for v in r.values()):
            raise ArithmeticError(f"non-finite exact row at N={r['N']}")
    return dict(
        experiment="aposteriori_linear_thm2_exact",
        params=params,
        coarse=list(coarse),
        rows=rows)


def compute(settings, results_dir):
    """Write the exact rows on the grids ``settings["coarse"]`` to ``results_dir``/linear/continuous/exact.json; return its path."""
    payload = build_payload(settings["coarse"])
    out = os.path.join(results_dir, RESULT)
    results_io.write_json(out, payload)
    s = summarise(payload["rows"])
    for r in payload["rows"]:
        print(f"  N={r['N']:4d}  Dc={r['Dc_population']:.15g}  R={r['R_population']:.15g}  "
              f"Dc/R={r['Dc_over_R_population']:.15g}")
    print(f"slopes: Dc {s['slope_Dc_vs_tau']}, R {s['slope_R_vs_tau']}; ratio band {s['Dc_over_R_band']}")
    print(f"wrote {out}")
    return out
