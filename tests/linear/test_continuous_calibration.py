"""The continuous-time comparison calibrates on an independent batch and freezes the amplitudes."""
import math

import numpy as np
import pytest

from experiments.linear.continuous import protocol
from mvfbsdej.linear import model
from mvfbsdej.linear.continuous import coarsen, exact_remainder

P = dict(model.DEFAULT)


def _coarse(x0, dW, dNc, N):
    dW_c, dNc_c = coarsen(dW, dNc, dW.shape[1] // N)
    return model.build_discrete(P, N, P["T"] / N, dW_c, dNc_c, x0)


def test_calibration_and_scoring_streams_are_distinct_and_reproducible():
    a1, b1 = protocol.spawn_streams(0)
    a2, b2 = protocol.spawn_streams(0)
    xa, xb = a1.normal(size=8), b1.normal(size=8)
    assert not np.allclose(xa, xb)
    assert np.array_equal(xa, a2.normal(size=8)) and np.array_equal(xb, b2.normal(size=8))
    other_a, _ = protocol.spawn_streams(1)
    assert not np.allclose(xa, other_a.normal(size=8))


def test_scoring_batches_use_the_calibration_amplitude_and_scale_quadratically():
    """Calibrate once on a small batch, then score two different batches. Each candidate carries the calibration
    amplitude, which is not the amplitude a refit on that scoring batch would give; its estimator is the unit
    estimator of the scoring batch times the amplitude squared; and the positive all-mode perturbation changes each
    of X, Y, Z, U and M."""
    N = 4
    rng_a, rng_b = protocol.spawn_streams(0)
    frozen = protocol.calibrate(P, [N], 30, rng_a)[N]
    assert frozen["R"] == exact_remainder(P, N)
    assert frozen["eps"]["remainder"] == 0.0
    tau = P["T"] / N
    for _ in range(2):
        coarse = _coarse(*protocol.draw(P, 30, N, rng_b), N)
        unit = protocol.perturbed_tuple(coarse, 1.0, N, tau)
        unit_Epi, _ = model.estimators(P, coarse, unit["X"], unit["Y"], unit["Z"], unit["U"], unit["M"], N, tau)
        base = protocol.perturbed_tuple(coarse, 0.0, N, tau)
        cands = list(protocol.candidates(P, coarse, N, tau, frozen))
        assert [c["eps"] for c in cands] == [frozen["eps"][name] for name, _ in protocol.TARGETS]
        for c in cands:
            if c["target_ratio"] == 0.0:
                continue
            assert c["eps"] != pytest.approx(math.sqrt(c["target_ratio"] * frozen["R"] / unit_Epi), rel=1e-6)
            assert c["Epi"] == pytest.approx(c["eps"] ** 2 * unit_Epi, rel=1e-10)
            for key in "XYZUM":
                assert not np.array_equal(c["tuple"][key], base[key]), key


def test_changing_the_scoring_future_leaves_the_candidate_past_unchanged():
    N, steps = 4, 8
    rng_a, rng_b = protocol.spawn_streams(0)
    frozen = protocol.calibrate(P, [N], 30, rng_a)[N]
    x0, dW, dNc = protocol.draw(P, 30, steps, rng_b)
    dW_alt, dNc_alt = dW.copy(), dNc.copy()
    dW_alt[:, 4:], dNc_alt[:, 4:] = 2.0 * dW[:, 4:], dNc[:, 4:] + 0.5
    first = protocol.candidates(P, _coarse(x0, dW, dNc, N), N, P["T"] / N, frozen)
    second = protocol.candidates(P, _coarse(x0, dW_alt, dNc_alt, N), N, P["T"] / N, frozen)
    half = N // 2
    for c1, c2 in zip(first, second):
        for key, upto in (("X", half + 1), ("Y", half + 1), ("M", half + 1), ("Z", half), ("U", half)):
            assert np.array_equal(c1["tuple"][key][:, :upto], c2["tuple"][key][:, :upto]), key
        assert not np.array_equal(c1["tuple"]["X"][:, half + 1:], c2["tuple"]["X"][:, half + 1:])


@pytest.mark.parametrize("unit_Epi, R", [(0.0, 1e-3), (1.0, float("inf"))], ids=["zero_unit_estimator", "infinite_remainder"])
def test_unusable_calibration_input_raises_for_a_positive_target(unit_Epi, R):
    with pytest.raises(ValueError, match="must be finite and positive to calibrate"):
        protocol.frozen_amplitude(unit_Epi, R, 1.0)
