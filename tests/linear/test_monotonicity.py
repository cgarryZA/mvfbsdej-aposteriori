"""The full-law and scalar monotonicity matrices against hand-written entries and eigenvalues, and the certificate producer
against the coefficients of the run it certifies."""
import json
import math

import numpy as np
import pytest

from experiments.linear import discrete
from experiments.linear import monotonicity as vbm
from mvfbsdej import fulllaw
from mvfbsdej.linear.model import interior_floor, interior_matrix
from tests.helpers import PREVIOUS, previous_result


def test_fulllaw_matrix_with_signed_couplings_has_the_manuscript_entries():
    """Signs, channel order, terminal scaling and the intensity factors, with b1 = 2, b2 = 3, nu1 = 2, c_G = 4."""
    args = (2.0, 3.0, 0.5, 0.5, -0.5, 0.75, 4.0, 2.0)
    assert np.array_equal(fulllaw.interior_matrix(*args), [[3, -0.5, 0, 0], [-0.5, 1.5, 0.25, -0.75],
                                                           [0, 0.25, 2, 0], [0, -0.75, 0, 4]])
    assert fulllaw.interior_floor(*args) > 0


def test_a_strong_jump_coupling_makes_the_fulllaw_floor_negative():
    """Y,U block [[1, -2], [-2, 2]] with W = diag(1, 2): the weighted block [[1, -sqrt(2)], [-sqrt(2), 1]] has
    eigenvalues 1 +- sqrt(2); the other two eigenvalues are 1."""
    assert fulllaw.interior_floor(1.0, 1.0, 0.0, 0.0, 0.0, 2.0, 1.0, 2.0) == pytest.approx(1 - math.sqrt(2), abs=1e-14)


def test_the_fulllaw_floor_is_the_weighted_minimum_for_any_jump_intensity():
    """b1 = b2 = c_G = 1, only lamU = 1/2: the Y,U block is [[1, -nu1/4], [-nu1/4, nu1]] and v = (0, 1, 0, 1/2) gives
    0.5 at nu1 = 4, where the raw minimum eigenvalue of the matrix is 0.697. The weighted block is
    [[1, -sqrt(nu1)/4], [-sqrt(nu1)/4, 1]], with minimum 1 - sqrt(nu1)/4: 0.5 at 4, 0.875 at 1/4, and the same as the raw
    minimum, 1 - 1/4, at unit intensity. At zero intensity the U coordinate drops out and the other coordinates give 1; a negative intensity raises."""
    def floor(nu1):
        return fulllaw.interior_floor(1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0, nu1)
    assert floor(4.0) == pytest.approx(0.5, abs=1e-14)
    raw = np.linalg.eigvalsh(fulllaw.interior_matrix(1.0, 1.0, 0.0, 0.0, 0.0, 0.5, 1.0, 4.0)).min()
    assert raw == pytest.approx(0.69722436, abs=1e-8)
    assert floor(0.25) == pytest.approx(0.875, abs=1e-14)
    assert floor(1.0) == pytest.approx(0.75, abs=1e-14)
    assert floor(0.0) == 1.0
    with pytest.raises(ValueError):
        floor(-1.0)


def test_scalar_matrix_entries_and_floor():
    """b1 = 2, b2 = 3, a_bar = -2, c_bar = 1, c_G = 4: matrix [[4, -2], [-2, 2]], eigenvalues 3 +- sqrt(5)."""
    assert np.array_equal(interior_matrix(2.0, 3.0, -2.0, 1.0, 4.0), [[4, -2], [-2, 2]])
    assert interior_floor(2.0, 3.0, -2.0, 1.0, 4.0) == pytest.approx(3 - math.sqrt(5), abs=1e-14)


def test_scalar_floor_is_capped_by_the_raw_feedback():
    """(10, 1, 0, 10, 1) has diagonal 11 and 10; the uncentred matrix minimum is 10, the common floor is b2 = 1."""
    assert np.array_equal(interior_matrix(10.0, 1.0, 0.0, 10.0, 1.0), [[11, 0], [0, 10]])
    assert interior_floor(10.0, 1.0, 0.0, 10.0, 1.0) == 1.0


def _override(monkeypatch, run, **params):
    runs = {k: dict(v) for k, v in discrete.PAPER["runs"].items()}
    runs[run]["params"] = dict(runs[run].get("params", {}), **params)
    monkeypatch.setitem(discrete.PAPER, "runs", runs)


def _previous(tmp_path):
    return previous_result(tmp_path / vbm.RESULT)


def test_a_drift_override_of_one_run_reaches_its_certificate(monkeypatch, tmp_path):
    """a_bar = 2 in the weak run alone: floor (0.8 - sqrt(4.04)) / 2 < 0, so the previous result stays."""
    _override(monkeypatch, "linear/discrete/weakmono.json", a_bar=2.0)
    out = _previous(tmp_path)
    with pytest.raises(RuntimeError, match="not monotone"):
        vbm.compute(vbm.PAPER, tmp_path)
    assert out.read_bytes() == PREVIOUS


def test_the_terminal_law_coefficient_bounds_the_certified_alpha(monkeypatch, tmp_path):
    """G_bar = -0.5: E<dg, dX> = E|dX|^2 - 0.5 |E dX|^2 >= 0.5 E|dX|^2, attained by a deterministic dX."""
    _override(monkeypatch, "linear/discrete/base.json", G_bar=-0.5)
    assert vbm.terminal_alpha_max(vbm.run_coefficients("base")) == 0.5
    with pytest.raises(RuntimeError, match="not monotone"):
        vbm.compute(dict(rows=[["base", 1.0]]), tmp_path)
    assert not list(tmp_path.iterdir())
    vbm.compute(dict(rows=[["base", 0.5]]), tmp_path)
    assert json.loads((tmp_path / vbm.RESULT).read_text(encoding="utf-8"))["couplings"]["G_bar"] == -0.5


def test_a_run_outside_the_scalar_g_equal_one_form_is_rejected(monkeypatch, tmp_path):
    _override(monkeypatch, "linear/discrete/strongmono.json", G=2.0)
    out = _previous(tmp_path)
    with pytest.raises(ValueError, match="G = 1"):
        vbm.compute(vbm.PAPER, tmp_path)
    assert out.read_bytes() == PREVIOUS


def test_the_base_fulllaw_certificate_must_use_the_fulllaw_study_feedback(monkeypatch, tmp_path):
    """Full-law DEFAULT beta1 = 0.1 alone: its matrix is indefinite, so the scalar run's beta1 = 1 must not certify it."""
    monkeypatch.setitem(fulllaw.DEFAULT, "beta1", 0.1)
    out = _previous(tmp_path)
    with pytest.raises(RuntimeError, match=r"beta1 is 1\.0 in the linear validation run but 0\.1 in the full-law"):
        vbm.compute(vbm.PAPER, tmp_path)
    assert out.read_bytes() == PREVIOUS
