"""Certificate that the scalar coefficients of the linear and full-tuple-law benchmarks have a positive interior
monotonicity floor.

``compute(PAPER, results_dir)`` writes linear/monotonicity.json. For each row it evaluates the floor
min(smallest eigenvalue of the 2x2 forward-only interior matrix, beta1, beta2), checks the terminal condition, and
evaluates the floor of the four-channel full-tuple-law interior matrix. These checks cover the scalar benchmark
coefficients only: they are not a full proof of Assumption (A4) and do not treat the vector rank case.

Each scalar row is certified with the coefficients of the linear validation run it names: that run's ``params``
over the benchmark's ``DEFAULT``. They are the coefficients of the linear benchmark of Section
6.1.1 with kappa_F = beta1, kappa_B = beta2 and g-bar = G_bar, in its scalar G = 1 form.
The interior matrix and floor are those of Remark D.1, with c_G = s_min(G)^-2 from
Assumption (A3). The terminal pairing E<dg, G dX> = E|G dX|^2 + g-bar |G E dX|^2 satisfies the terminal
inequality of Assumption (A4) exactly for 0 <= alpha <= 1 + min(g-bar, 0) (Jensen's inequality, attained
by a centred or a deterministic dX); the remark takes alpha = 1, which needs g-bar >= 0. The full-law floor is
the smallest eigenvalue of the 4x4 matrix of Remark D.2 with each row's feedback pair and the remaining full-law coefficients fixed; the base
row's feedback pair (beta1, beta2) must equal the full-law ``DEFAULT`` pair, or nothing is certified or written.
"""
import os

from ..common import results_io
from mvfbsdej.linear import model
from mvfbsdej import fulllaw as _FULLLAW
from mvfbsdej.linear.model import interior_floor, interior_matrix
from . import discrete

RESULT = "linear/monotonicity.json"

# Rows (name, alpha): the base benchmark and the strong and weak feedback variants of the linear validation
# sweeps, each with the terminal coercivity alpha it is certified with.
PAPER = {
    "rows": [
        ["base", 1.0],
        ["strong", 1.0],
        ["weak", 1.0],
    ],
}
_VARIANT_RUN = {"base": "linear/discrete/base.json",
                "strong": "linear/discrete/strongmono.json",
                "weak": "linear/discrete/weakmono.json"}


def run_coefficients(name):
    """The coefficients of the linear validation run of row ``name``: its ``params`` over ``DEFAULT``."""
    run = discrete.PAPER["runs"][_VARIANT_RUN[name]]
    p = dict(model.DEFAULT, **run.get("params", {}))
    if float(p["G"]) != 1.0:
        raise ValueError(
            f"row {name!r}: the scalar benchmark coefficients are its G = 1 form; got G={p['G']!r}")
    return p


def terminal_alpha_max(p):
    """The largest alpha with E<dg, G dX> >= alpha E|G dX|^2 for the terminal map g = G x + G_bar E x, G = 1."""
    return 1.0 + min(float(p["G_bar"]), 0.0)


def compute(settings, results_dir):
    """Certify every row of ``settings["rows"]`` and write ``results_dir``/linear/monotonicity.json.

    Raises ``RuntimeError`` and writes nothing when a row is not monotone. Returns the written path.
    """
    fl = _FULLLAW.DEFAULT
    lams = (fl["lamX"], fl["lamY"], fl["lamZ"], fl["lamU"])
    print("Direct benchmark monotonicity-floor certificate ((mono) floor); "
          "no smallness constant c_0 invoked:")
    rows, couplings = [], set()
    interior_ok = fulllaw_ok = True
    for name, alpha in settings["rows"]:
        alpha = float(alpha)
        p = run_coefficients(name)
        b1, b2 = p["beta1"], p["beta2"]
        if name == "base":
            for key in ("beta1", "beta2"):
                if p[key] != fl[key]:
                    raise RuntimeError(
                        f"the shared base certificate needs one feedback pair: {key} is {p[key]!r} in the linear "
                        f"validation run but {fl[key]!r} in the full-law study's DEFAULT")
        c_G = float(p["G"]) ** -2
        floor = interior_floor(b1, b2, p["a_bar"], p["c_bar"], c_G)
        terminal_ok = 0.0 <= alpha <= terminal_alpha_max(p)
        cert = (floor > 0.0) and terminal_ok
        interior_ok = interior_ok and cert
        print(f"  {name:7s} b1=b2={b1:<4} interior floor={floor:.4f}  "
              f"terminal(alpha={alpha:g}): {'ok' if terminal_ok else 'FAIL'}  certified={cert}")
        flf = _FULLLAW.interior_floor(b1, b2, *lams, _FULLLAW.C_G, fl["nu1"])
        fulllaw_ok = fulllaw_ok and flf > 0.0
        print(f"  {name:7s} b1=b2={b1:<4} 4-channel weighted floor={flf:.4f}  "
              f"certified={flf > 0.0}")
        couplings.add((p["a_bar"], p["c_bar"], p["G_bar"]))
        rows.append(dict(name=name, beta1=b1, beta2=b2, alpha=alpha, c_G=c_G,
                         interior_floor=floor,
                         interior_matrix=interior_matrix(b1, b2, p["a_bar"], p["c_bar"], c_G).tolist(),
                         fulllaw_floor=flf,
                         fulllaw_matrix=_FULLLAW.interior_matrix(
                             b1, b2, *lams, _FULLLAW.C_G, fl["nu1"]).tolist()))
    if not interior_ok:
        raise RuntimeError("at least one benchmark row is not monotone")
    if not fulllaw_ok:
        raise RuntimeError("the four-channel full-tuple-law matrix is not positive for some variant")
    if len(couplings) != 1:
        raise RuntimeError(f"the rows' couplings (a_bar, c_bar, G_bar) differ: {sorted(couplings)}")
    (a_bar, c_bar, G_bar), = couplings
    payload = dict(
        experiment="aposteriori_benchmark_monotonicity",
        couplings=dict(a_bar=a_bar, c_bar=c_bar, G_bar=G_bar),
        rows=rows,
        fulllaw=dict(
            couplings=dict(lamX=fl["lamX"], lamY=fl["lamY"], lamZ=fl["lamZ"], lamU=fl["lamU"],
                           nu1=fl["nu1"], c_G=_FULLLAW.C_G)))
    out = os.path.join(results_dir, RESULT)
    results_io.write_json(out, payload)
    print(f"wrote {out}")
    return out
