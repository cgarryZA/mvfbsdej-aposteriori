"""Validation of the state-nonlinear reference on a two-step record with explicit fields: the required analytic
fields and time steps, the stated limits, and the agreement of a rebuilt reference with the record."""

import pytest

from experiments.state_nonlinear import reference_validation as RV
from experiments.common import results_io
from mvfbsdej import state_nonlinear as SN
from mvfbsdej.methods import tabulated_euler as TE

SETTINGS = dict(N=2, analytic_tol=1e-11, projection_tol=1e-8, integration_change_tol=1e-10)


def _record():
    return dict(analytic_linear={k: 1e-14 for k in RV.ANALYTIC},
                projection_residuals=dict(per_level=[dict(i=i, r0=1e-10, rZ=1e-10, rU=1e-11, integration_change=1e-13)
                                                     for i in range(2)]))


def _fails(mutate, match):
    bad = _record()
    mutate(bad)
    with pytest.raises(ValueError, match=match):
        RV.check_validation(bad, SETTINGS)


def test_record_must_hold_every_analytic_field_and_each_time_step_once():
    RV.check_validation(_record(), SETTINGS)
    levels = lambda v: v["projection_residuals"]["per_level"]
    _fails(lambda v: v["analytic_linear"].clear(), "max_dev_v = None")
    _fails(lambda v: v["analytic_linear"].pop("max_abs_M"), "max_abs_M = None")
    _fails(lambda v: levels(v).clear(), r"missing \[0, 1\]")
    _fails(lambda v: levels(v).pop(1), r"missing \[1\]")
    _fails(lambda v: levels(v).__setitem__(1, dict(levels(v)[0])), r"duplicate \[0\]; projection steps: missing \[1\]")
    _fails(lambda v: levels(v).append(dict(levels(v)[0], i=2)), r"unexpected \[2\]")
    _fails(lambda v: levels(v)[1].pop("integration_change"), "integration_change = None")
    _fails(lambda v: (levels(v)[0].__setitem__("i", False), levels(v)[1].__setitem__("i", True)), "not an integer")


def test_a_measured_residual_outside_its_stated_limit_is_refused(tmp_path):
    levels = lambda v: v["projection_residuals"]["per_level"]
    _fails(lambda v: v["analytic_linear"].__setitem__("max_dev_v", 2e-11), "max_dev_v")
    _fails(lambda v: v["analytic_linear"].__setitem__("max_dev_z", -1e-15), "max_dev_z")
    _fails(lambda v: v["analytic_linear"].__setitem__("max_abs_M", float("nan")), "max_abs_M")
    _fails(lambda v: levels(v)[1].__setitem__("rZ", 1e-7), "level 1 rZ")
    _fails(lambda v: levels(v)[0].__setitem__("integration_change", 1e-9), "level 0 integration_change")
    _fails(lambda v: levels(v)[1].__setitem__("r0", float("inf")), "level 1 r0")
    _fails(lambda v: levels(v)[0].__setitem__("r0", -1), "level 0 r0 = -1")
    path = tmp_path / "validation.json"
    results_io.write_json(str(path), _record())
    assert RV.load_validation(str(path), SETTINGS) == _record()
    with pytest.raises(FileNotFoundError):
        RV.load_validation(str(tmp_path / "missing.json"), SETTINGS)


def test_a_rebuilt_reference_must_match_the_record_of_the_reference_scored():
    cfg = TE.ReferenceConfig(dx=0.5, L=2.0, Q=8, tail_tol=1e-14, root_tol=1e-12)
    ref = TE.build_reference(dict(SN.DEFAULT), 2, 0.5, cfg, family=SN.family(SN.DEFAULT))
    record = dict(config=dict(dx=0.5, L=2.0, Q=8, tail_tol=ref.cfg.tail_tol, root_tol=ref.cfg.root_tol),
                  params=ref.p, N=2, tau=0.5)
    RV.check_reference_record(ref, record, "production")
    for key, value in (("config", dict(record["config"], dx=0.25)), ("N", 4), ("tau", 0.25),
                       ("params", dict(ref.p, sig0=0.6))):
        with pytest.raises(ValueError, match=key):
            RV.check_reference_record(ref, dict(record, **{key: value}), "finer")
