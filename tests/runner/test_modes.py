"""The runner's rescore and retrain modes on stand-in studies that record which step ran, and its check of the LSMC
selection against the frozen production configuration."""
import functools
import types
from pathlib import Path

import pytest

from experiments import runner
from experiments.linear.cohorts import FROZEN
from experiments.linear.lsmc import selection, tuning


@pytest.mark.parametrize("theta", [FROZEN["theta"], 0.5])
def test_the_selection_check_reports_each_differing_setting_and_exits_zero(tmp_path, monkeypatch, capsys, theta):
    """The sweep and the selection are stubbed: the sweep writes a marker, the selection returns the frozen
    configuration or one with another theta. Either way the exit code is 0, the marker is kept in
    rerun-lsmc-selection/, rerun/ is left untouched, and a differing theta is printed with its frozen and selected
    values."""
    rerun = tmp_path / "rerun"
    rerun.mkdir()
    (rerun / "retrained.txt").write_text("hours of work")
    monkeypatch.setattr(runner, "RERUN", rerun)
    monkeypatch.setattr(runner, "SELECTION_CHECK", tmp_path / "rerun-lsmc-selection")

    def sweep(out_dir):
        Path(out_dir).mkdir(parents=True)
        (Path(out_dir) / "marker").write_text("swept")
    monkeypatch.setattr(tuning, "sweep", sweep)
    monkeypatch.setattr(selection, "select",
                        lambda dev_dir, out_path: {**{k: FROZEN[k] for k in ("basis", "ridge", "continuation")},
                                                   "theta": theta})
    assert runner.main(["check-lsmc-selection"]) == 0
    tuning_dir = tmp_path / "rerun-lsmc-selection" / "results" / "linear" / "lsmc" / "tuning"
    assert (tuning_dir / "marker").read_text() == "swept"
    assert _tree(rerun) == {"retrained.txt": "hours of work"}
    out = capsys.readouterr().out
    if theta == FROZEN["theta"]:
        assert "the selection equals the frozen production configuration" in out
    else:
        assert f"theta: frozen {FROZEN['theta']!r}, selected 0.5" in out


def test_the_selection_check_propagates_a_sweep_failure(tmp_path, monkeypatch):
    """An error inside the sweep is not a selection outcome: it propagates and no output directory is written; only the
    staging directory is left."""
    monkeypatch.setattr(runner, "RERUN", tmp_path / "rerun")
    monkeypatch.setattr(runner, "SELECTION_CHECK", tmp_path / "rerun-lsmc-selection")

    def sweep(out_dir):
        raise OSError("disk full")
    monkeypatch.setattr(tuning, "sweep", sweep)
    with pytest.raises(OSError, match="disk full"):
        runner.main(["check-lsmc-selection"])
    assert [p.name for p in tmp_path.iterdir() if not p.name.startswith(".rerun-lsmc-selection-")] == []


# --- rescore and retrain on marker studies ---------------------------------------------------------------------

def _marker_studies(monkeypatch, tmp_path):
    """Two stand-in studies whose values say where they came from, a saved tree of their own distinguishable values
    and a stale rerun/. "closed" computes closed.json; "net" trains net.ckpt and scores it into net.json. Returns the
    saved tree."""
    saved = tmp_path / "saved"
    saved.mkdir()
    for name, text in (("closed.json", "saved-closed"), ("net.json", "saved-net"), ("net.ckpt", "saved-ckpt")):
        (saved / name).write_text(text)
    rerun = tmp_path / "rerun"
    rerun.mkdir()
    (rerun / "stale.txt").write_text("stale")

    def write(path, text):
        Path(path).write_text(text)
    closed = types.SimpleNamespace(
        RESULT="closed.json", compute=lambda s, results: write(Path(results) / "closed.json", "computed-closed"))
    net = types.SimpleNamespace(
        train=lambda s, results, dev: write(Path(results) / "net.ckpt", "trained"),
        score=lambda s, results, ckpts, dev: write(Path(results) / "net.json",
                                                   f"scored({(Path(ckpts) / 'net.ckpt').read_text()})"))
    modules = {"closed": closed, "net": net}
    monkeypatch.setattr(runner, "STUDIES", ("closed", "net"))
    monkeypatch.setattr(runner, "_module", modules.__getitem__)
    monkeypatch.setattr(runner, "RERUN", rerun)
    monkeypatch.setattr(runner, "device", lambda: "cpu")
    monkeypatch.setattr(runner, "rescore_results", functools.partial(runner.rescore_results, saved=saved))
    return saved


def _tree(d):
    return {f.name: f.read_text() for f in d.iterdir()}


def test_rescore_reuses_the_closed_form_result_and_scores_the_saved_checkpoint(tmp_path, monkeypatch):
    saved = _marker_studies(monkeypatch, tmp_path)
    assert runner.main(["rescore"]) == 0
    rerun = tmp_path / "rerun"
    assert sorted(p.name for p in rerun.iterdir()) == ["results"]
    assert _tree(rerun / "results") == {"closed.json": "saved-closed", "net.json": "scored(saved-ckpt)"}
    assert _tree(saved) == {"closed.json": "saved-closed", "net.json": "saved-net", "net.ckpt": "saved-ckpt"}


def test_retrain_computes_trains_and_scores_the_new_checkpoint(tmp_path, monkeypatch):
    saved = _marker_studies(monkeypatch, tmp_path)
    assert runner.main(["retrain"]) == 0
    rerun = tmp_path / "rerun"
    assert sorted(p.name for p in rerun.iterdir()) == ["results"]
    assert _tree(rerun / "results") == {"closed.json": "computed-closed", "net.ckpt": "trained",
                                        "net.json": "scored(trained)"}
    assert _tree(saved) == {"closed.json": "saved-closed", "net.json": "saved-net", "net.ckpt": "saved-ckpt"}
