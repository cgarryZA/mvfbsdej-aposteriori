"""The bundled certifier reads the scalar linear benchmark's tuple: a constant Z shift on one worked step."""
import numpy as np
import pytest

from mvfbsdej.linear import model


def test_constant_z_shift_gives_the_known_squared_error_and_estimator():
    """One step of length 1, two paths with Brownian increments -1 and +1, zero initial states and compensated jumps,
    beta1 = 1/2, and a shift of 1/4 in Z. Then D_pi = (1/4)^2 = 1/16 and E_pi = 5/64, each checked on its own because
    their ratio alone could hide a common factor."""
    from fbsdej_certify import certify, dpi, linear_model

    p = dict(model.DEFAULT, beta1=0.5)
    ex = model.build_discrete(p, 1, 1.0, np.array([[-1.0], [1.0]]), np.zeros((2, 1)), np.zeros(2))
    Zh = ex["Z"] + 0.25
    M0 = np.zeros((2, 2))
    out = certify(linear_model(p), ex["X"], ex["Y"], Zh, ex["U"], M0, ex["dW"], ex["dNc"], 1.0, 1,
                  xi0=ex["X"][:, 0], law=ex["m"])
    D = dpi(ex["X"], ex["Y"], Zh, ex["U"], M0, ex["X"], ex["Y"], ex["Z"], ex["U"], p["nu1"], 1.0, 1)
    assert D == pytest.approx(1 / 16, rel=1e-14, abs=0)
    assert out["Epi"] == pytest.approx(5 / 64, rel=1e-14, abs=0)
