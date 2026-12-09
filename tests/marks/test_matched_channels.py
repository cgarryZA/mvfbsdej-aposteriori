"""For each seed and grid the matched-channel study draws one calibration batch, shared by every mode and target, and
scores the perturbed candidates on an independent batch. Two targets of one mode share that batch's unit error, which
the worked check below recomputes."""
import numpy as np
import pytest

from experiments.marks import matched_channels
from mvfbsdej.marks import continuous


def test_each_target_is_scaled_by_the_error_of_an_independent_calibration_batch():
    paths, steps, targets = 8, 2, [1 / 16, 1 / 4]
    params, tau = dict(continuous.DEFAULT), 1.0 / steps
    batch_a = continuous.simulate_exact(params, steps, tau, paths, np.random.default_rng(np.random.SeedSequence(3).spawn(1)[0]))
    batch_b = continuous.simulate_exact(params, steps, tau, paths, np.random.default_rng(3))
    # With unit horizon and intensity the unit Uoff error is the mean of (sin X + 1/2)^2 over paths and left nodes.
    unit_a, unit_b = (np.mean((np.sin(b["X"][:, :steps]) + 0.5) ** 2) for b in (batch_a, batch_b))
    assert abs(unit_a - unit_b) > 0.01 * unit_a

    doc = matched_channels.experiment([steps], paths, [3], targets, 1.0, ["Uoff"])
    assert [r["target_Dpi"] for r in doc["rows"]] == targets
    for r, target in zip(doc["rows"], targets):
        assert r["calibration_unit_Dpi"] == pytest.approx(unit_a, rel=1e-9)
        assert r["amplitude"] == pytest.approx(np.sqrt(target / unit_a), rel=1e-9)
        assert r["Dpi"] == pytest.approx(target * unit_b / unit_a, rel=1e-9)


def test_the_scoring_sample_of_a_grid_is_released_before_the_next_grid_starts_calibration(monkeypatch):
    """When the second grid draws its calibration sample, the first grid's scoring arrays are already gone."""
    import gc
    import weakref
    live, seen = [], []
    real = continuous.simulate_exact

    def traced(params, n, tau, paths, rng):
        out = real(params, n, tau, paths, rng)
        if len(live) % 2 == 0:                       # a calibration draw: the scoring sample of the earlier grid
            gc.collect()
            seen.append([r() is not None for r in live[-1:]])
        live.append(weakref.ref(out["X"]))
        return out

    monkeypatch.setattr(continuous, "simulate_exact", traced)
    matched_channels.experiment([2, 3], 8, [3], [1 / 4], 1.0, ["Uoff"])
    assert seen == [[], [False]]
