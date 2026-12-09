"""The LSMC selection rule and its catalogue reader on tiny hand-ranked development records."""
import json

import pytest

from experiments.linear.lsmc import selection as slc
from tests.helpers import edit_json

SEEDS = [1, 2]
ITERS = 2


def _cfg(basis, ridge, theta, continuation=None):
    return dict(basis=basis, ridge=ridge, theta=theta, continuation=continuation)


CATALOGUE = [_cfg("LIN", 0.0, 1.0), _cfg("LIN", 0.0, 0.5), _cfg("QC", 0.0, 0.75), _cfg("LIN", 0.0, 0.75),
             _cfg("LIN", 1e-6, 0.75), _cfg("QC", 0.0, 0.75, (1, 2))]


def _rows(mse, inc, cond):
    return [dict(k=k, lam=1.0, mse=mse, cond=cond, max_abs=1.0, incY=inc, incZ=1e-4, incU=1e-4, finite=True)
            for k in (1, 2)]


def _failed():
    return [dict(k=1, lam=1.0, mse=None, cond=None, max_abs=None, incY=None, incZ=None, incU=None, finite=False)]


def _setup(monkeypatch, tmp_path, lin, cont_inc):
    """Write one record per catalogue entry into tmp_path/dev and make the selector read that catalogue and those
    seeds. The theta = 1 configuration fails on seed 2 after one iterate. At theta = 0.75 the quadratic has error 1, the
    unregularised linear fit lin[0] and the ridge-linear fit lin[1]; the unregularised fit has the larger condition
    number and every plain winner has final increment 0.0002."""
    monkeypatch.setattr(slc, "configurations", lambda: CATALOGUE)
    monkeypatch.setattr(slc, "DEV_SEEDS", SEEDS)
    dev = tmp_path / "dev"
    dev.mkdir()
    mse = {"LIN_r0_t1": 0.5, "LIN_r0_t0.5": 0.1, "QC_r0_t0.75": 1.0, "LIN_r0_t0.75": lin[0],
           "LIN_r1e-06_t0.75": lin[1], "QC_r0_t0.75_cont": 1.0}
    inc = {"LIN_r0_t1": 1e-4, "LIN_r0_t0.5": 1e-5, "QC_r0_t0.75": 2e-4, "LIN_r0_t0.75": 2e-4,
           "LIN_r1e-06_t0.75": 2e-4, "QC_r0_t0.75_cont": cont_inc}
    for cfg in CATALOGUE:
        name = slc.config_name(cfg)
        cond = 50.0 if name == "LIN_r0_t0.75" else 10.0
        seeds = {str(s): _rows(mse[name], inc[name], cond) for s in SEEDS}
        if cfg["theta"] == 1.0:
            seeds["2"] = _failed()
        cont = None if cfg["continuation"] is None else list(cfg["continuation"])
        (dev / f"{name}.json").write_text(json.dumps(dict(config=dict(cfg, continuation=cont), iters=ITERS,
                                                           seeds=seeds)), encoding="utf-8")
    return dev


def test_the_unregularised_linear_fit_wins_inside_the_five_percent_band(monkeypatch, tmp_path):
    """theta = 1 fails on seed 2, so the stable theta = 0.75 is used although theta = 0.5 has the smallest error. There
    the quadratic has error 1, the ridge-linear fit 1.03 and the linear fit 1.05, exactly on the band: linear beats
    quadratic, and ridge zero beats the smaller condition number of the ridge fit. The continuation, with the larger
    final increment, loses."""
    dev = _setup(monkeypatch, tmp_path, (1.05, 1.03), 3e-4)
    out = slc.select(dev, tmp_path / "sel.json")
    assert out["selected"] == "LIN_r0_t0.75" and out["stable_thetas"] == [0.5, 0.75]


@pytest.mark.parametrize("cont_inc, winner", [(3e-4, "QC_r0_t0.75"), (2e-4, "QC_r0_t0.75_cont")])
def test_the_quadratic_wins_outside_the_band_and_the_continuation_wins_only_a_tie(monkeypatch, tmp_path, cont_inc,
                                                                                  winner):
    """With the linear errors at 1.06 and 1.07 the quadratic is the only fit in the band. A continuation with a larger
    final increment loses to it; one with the same final increment, 0.0002, wins."""
    dev = _setup(monkeypatch, tmp_path, (1.06, 1.07), cont_inc)
    assert slc.select(dev, tmp_path / "sel.json")["selected"] == winner


def _truncate(dev):
    edit_json(dev / "LIN_r0_t0.75.json", lambda r: r["seeds"].update({"2": r["seeds"]["2"][:1]}))


@pytest.mark.parametrize("damage, match", [
    (lambda dev: (dev / "LIN_r0_t0.75.json").unlink(), "LIN_r0_t0.75"),
    (lambda dev: edit_json(dev / "LIN_r0_t0.75.json", lambda r: r["config"].update(theta=0.9)),
     r"LIN_r0_t0.75.json: config .* differs from the declared .* in \['theta'\]"),
    (lambda dev: edit_json(dev / "LIN_r0_t0.75.json", lambda r: r["seeds"].update({"3": r["seeds"].pop("2")})),
     r"LIN_r0_t0.75.json: development seeds missing \['2'\], unexpected \['3'\]"),
    (_truncate, r"LIN_r0_t0.75.json: seed 2 has 1 finite iterates of 2 scheduled"),
    (lambda dev: edit_json(dev / "LIN_r0_t0.75.json", lambda r: r["seeds"]["2"][1].update(k=3)),
     r"LIN_r0_t0.75.json: seed 2 iterates are not numbered 1 to 2"),
])
def test_a_damaged_development_record_is_refused_before_the_selection_is_replaced(monkeypatch, tmp_path, damage,
                                                                                    match):
    """A missing file, a record labelled with another configuration, another seed in place of an expected one, a
    finite history cut before its last scheduled iteration and misnumbered iterates are all refused naming the file,
    while the history of the
    theta = 1 configuration that failed after one iterate stays valid. The earlier selection is untouched."""
    dev = _setup(monkeypatch, tmp_path, (1.05, 1.03), 3e-4)
    out = tmp_path / "sel.json"
    out.write_text("previous", encoding="utf-8")
    damage(dev)
    with pytest.raises((FileNotFoundError, ValueError), match=match):
        slc.select(dev, out)
    assert out.read_text(encoding="utf-8") == "previous"
