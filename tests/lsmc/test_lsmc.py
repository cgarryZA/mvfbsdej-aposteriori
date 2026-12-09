"""Tests for the shared LSMC regression: a fit with known raw coefficients through the standardised basis, a ridge fit
with known shrinkage and the scoring of fitted fields from NumPy samples alone."""
import json
import os
import subprocess
import sys

import numpy as np

from mvfbsdej.methods import lsmc


def test_a_noiseless_quadratic_fit_returns_the_raw_coefficients():
    """Values 2 - 3 x + x^2 / 2 at the abscissae 1, 3, 8 (mean 4) are -1/2, -5/2, 10. The fit in the basis standardised
    at that mean and standard deviation returns the raw coefficients (2, -3, 1/2); the linear term alone cannot."""
    x = np.array([1.0, 3.0, 8.0])
    y = np.array([-0.5, -2.5, 10.0])
    mu, sd = x.mean(), x.std()
    assert mu == 4.0
    coef, sv = lsmc.fit(lsmc.design(x, mu, sd, "QC"), y, 0.0)
    assert not np.allclose(coef, [2.0, -3.0, 0.5], atol=1e-3)
    assert np.allclose(lsmc.to_raw(coef, mu, sd, "QC"), [2.0, -3.0, 0.5], rtol=0, atol=1e-12)
    assert sv[-1] > 0
    lin, _ = lsmc.fit(lsmc.design(x, mu, sd, "LIN"), y, 0.0)
    assert not np.allclose(lsmc.to_raw(lin, mu, sd, "LIN"), [2.0, -3.0, 0.0], atol=1e-3)


def test_a_ridge_fit_shrinks_each_target_column_by_its_own_factor():
    """The rows (1, -1), (1, -1), (1, 1), (1, 1) have Gram matrix 4 I, so ridge 4 halves the least-squares coefficients
    of every target column: intercepts (2, -4, 8) and slopes (6, 2, -2) become (1, -2, 4) and (3, 1, -1)."""
    phi = np.array([[1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [1.0, 1.0]])
    a0, a1 = np.array([2.0, -4.0, 8.0]), np.array([6.0, 2.0, -2.0])
    targets = a0 + phi[:, 1:] * a1
    coef, sv = lsmc.fit(phi, targets, 4.0)
    assert np.allclose(coef, [[1.0, -2.0, 4.0], [3.0, 1.0, -1.0]], rtol=0, atol=1e-12)
    assert np.allclose(sv, [2.0, 2.0], rtol=0, atol=1e-12)
    plain, _ = lsmc.fit(phi, targets, 0.0)
    assert np.allclose(plain, [a0, a1], rtol=0, atol=1e-12)


# A perturbed exact linear tuple as polynomial fields, scored on supplied NumPy pilot and scoring samples.
SCORE_NUMPY_CANDIDATE = """
import json
import numpy as np
from mvfbsdej.linear import model
from mvfbsdej.methods import lsmc, split_sample

def run():
    p, N = dict(model.DEFAULT), 4
    tau = p["T"] / N
    A, _, C, _ = model.solve_deterministic(p, N, tau)
    sig, h = p["sig0"] / (1 + p["beta1"] * A[1:]), p["h0"] / (1 + p["beta1"] * A[1:])
    zeros = np.zeros(N)
    fields = lsmc.Fields(1.05 * np.stack([C, A, np.zeros(N + 1)], 1), np.stack([A[1:] * sig, zeros, zeros], 1),
                         np.stack([A[1:] * h, zeros, zeros], 1))
    pilot = split_sample.ModelData(*model.draw_driving(p, N, tau, 64, np.random.default_rng(1)), N, tau, p)
    dW, dNc, x0 = model.draw_driving(p, N, tau, 64, np.random.default_rng(2))
    scored = split_sample.score_candidate(lsmc.EVALUATION, fields, pilot, split_sample.ModelData(dW, dNc, x0, N, tau, p),
                                          model.build_discrete(p, N, tau, dW, dNc, x0))
    return dict(D_pi=scored.D_pi, E_pi=scored.channels["E_pi"], sup_abs=scored.sup_abs)
"""


def test_fitted_fields_are_scored_from_numpy_samples_in_an_interpreter_without_torch():
    """The perturbed exact fields get a positive E_pi and D_pi from the shared scorer, and the scores are the same in
    a fresh interpreter in which importing torch fails."""
    namespace = {}
    exec(SCORE_NUMPY_CANDIDATE, namespace)
    here = namespace["run"]()
    assert here["D_pi"] > 0 and here["E_pi"] > 0 and here["sup_abs"] > 0
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    script = "\n".join(["import sys", "sys.modules['torch'] = None", f"sys.path.insert(0, {root!r})",
                        SCORE_NUMPY_CANDIDATE, "print(json.dumps(run()))"])
    # -P keeps the working directory off sys.path and -B writes no bytecode beside the sources; the user site, where
    # NumPy may be installed, stays importable.
    out = subprocess.run([sys.executable, "-P", "-B", "-c", script], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == here
