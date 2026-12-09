"""The simulated continuous-time comparison on a small run: the cells it scores, the reported upper-comparison ratio,
which is measured and not gated, and the slope conditions that decide whether a result is written."""
import json
import math

import pytest

from experiments.linear.continuous import protocol, simulated
from tests.helpers import PREVIOUS, previous_result

GRIDS = [15, 30, 60]
SETTINGS = dict(coarse=GRIDS, eps=0.05, seed=0,
                runs={"linear/continuous/main.json": dict(m_fine=120, n_paths=400, n_calibration_paths=400)})


@pytest.fixture(scope="module")
def run():
    return simulated.run(GRIDS, 120, 400, 400, 0.05, 0)


def test_a_run_scores_every_grid_and_every_regime_of_each(run):
    payload, _ = run
    assert [r["N"] for r in payload["rows"]] == GRIDS
    assert [(r["N"], r["regime"]) for r in payload["regimes"]] == [(N, name) for N in GRIDS
                                                                   for name, _ in protocol.TARGETS]
    assert payload["targets"] == [t for _, t in protocol.TARGETS] and payload["calibration_grid"] == 60
    assert all(r["R"] == r_grid["R_exact"] for r_grid in payload["rows"]
               for r in payload["regimes"] if r["N"] == r_grid["N"])


def test_the_remainder_regime_is_the_unperturbed_tuple_and_the_others_reach_their_targets_on_the_calibration_batch(run):
    """Amplitude 0 leaves the exact coarse tuple, whose estimator is at round-off. The balanced and estimator regimes
    are calibrated on batch A to E_pi = R and 10 R; on the independent batch B of 400 paths they come within a
    factor two."""
    payload, _ = run
    for r in payload["regimes"]:
        ratio = r["Epi"] / r["R"]
        if r["regime"] == "remainder":
            assert r["eps"] == 0.0 and ratio < 1e-20
        else:
            assert 0.5 * r["target_ratio"] < ratio < 2.0 * r["target_ratio"]


def test_the_upper_comparison_ratio_is_reported_with_its_grid_and_is_not_a_condition(run):
    """The summary carries the largest Dc_pert / (E_pi + R) over the grids and the grid it occurs on. No acceptance
    condition mentions it and the payload records no gate constant: the two conditions are the proxy slopes."""
    payload, conditions = run
    ratios = {r["N"]: r["Dc_pert"] / (r["Epi"] + r["R_exact"]) for r in payload["rows"]}
    worst = max(ratios, key=ratios.get)
    assert payload["summary"]["Dc_pert_over_Epi_plus_R_max"] == dict(ratio=ratios[worst], N=worst)
    assert math.isfinite(ratios[worst]) and ratios[worst] > 0
    assert "gate_constants" not in payload
    assert [c[0] for c in conditions] == ["proxy slope of Dc against tau", "proxy slope of R against tau"]


def test_compute_writes_a_run_whose_slopes_are_in_the_band_and_refuses_one_outside_it(tmp_path, monkeypatch):
    """With the band opened to every slope the run is written with a PASS verdict. With an empty band it raises,
    naming the comparison and the slope, and the previous result keeps its bytes."""
    monkeypatch.setattr(simulated, "SLOPE_BAND", (-math.inf, math.inf))
    (path,) = simulated.compute(SETTINGS, str(tmp_path))
    doc = json.loads(open(path, encoding="utf-8").read())
    assert doc["summary"]["verdict"].startswith("PASS") and doc["m_fine"] == 120

    out = previous_result(tmp_path / "linear/continuous/main.json")
    monkeypatch.setattr(simulated, "SLOPE_BAND", (0.0, 0.0))
    with pytest.raises(RuntimeError, match=r"continuous-time comparison linear/continuous/main\.json.*proxy slope of Dc"):
        simulated.compute(SETTINGS, str(tmp_path))
    assert out.read_bytes() == PREVIOUS
