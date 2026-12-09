"""Replacement of rerun/: a failed run keeps the last successful output."""
import os
import re

import pytest

from experiments import runner


def _publish(marker):
    """A run that writes one file recording which run it was."""
    return lambda staging: (staging / "marker.txt").write_text(marker)


@pytest.mark.parametrize("failure", [RuntimeError("LaTeX build failed"), KeyboardInterrupt()])
def test_a_failed_or_interrupted_run_keeps_its_partial_output_and_the_last_successful_run(tmp_path, monkeypatch,
                                                                                         capsys, failure):
    """The staging directory of a run that raises or is interrupted after writing a file holds that file at the printed
    path; the original exception propagates and rerun/ keeps the bytes of the last successful run."""
    monkeypatch.setattr(runner, "RERUN", tmp_path / "rerun")
    runner.in_rerun("first", _publish("first run"))

    def failing_build(staging):
        (staging / "checkpoint.bin").write_bytes(b"completed training")
        raise failure
    with pytest.raises(type(failure)) as info:
        runner.in_rerun("second", failing_build)
    assert info.value is failure
    assert (tmp_path / "rerun" / "marker.txt").read_bytes() == b"first run"
    err = capsys.readouterr().err
    (staging,) = [name for name in os.listdir(tmp_path) if name != "rerun"]
    assert str(tmp_path / staging) in err
    assert (tmp_path / staging / "checkpoint.bin").read_bytes() == b"completed training"


@pytest.mark.parametrize("restore_fails", [False, True])
def test_a_failed_install_after_the_old_output_moved_aside_keeps_it(tmp_path, monkeypatch, restore_fails):
    """The staging directory cannot be renamed to the vacant destination: the previous output is back at rerun/ or, when it cannot be put back either, at the place the error names. The new
    output stays in its staging directory."""
    monkeypatch.setattr(runner, "RERUN", tmp_path / "rerun")
    runner.in_rerun("first", _publish("previous"))
    real_rename = os.rename

    def rename(src, dst):
        if str(dst) == str(runner.RERUN) and (restore_fails or "-old" not in str(src)):
            raise PermissionError("cannot rename into rerun/")
        return real_rename(src, dst)
    monkeypatch.setattr(os, "rename", rename)
    with pytest.raises(RuntimeError, match="could not replace") as info:
        runner.in_rerun("second", _publish("new"))
    staging = re.search(r"the output of this run is in (.+)$", str(info.value)).group(1)
    assert (tmp_path / staging / "marker.txt").read_text() == "new"
    if restore_fails:
        previous = re.search(r"the previous output remains in (.+?)\);", str(info.value)).group(1)
        assert (tmp_path / previous / "marker.txt").read_text() == "previous"
        assert sorted(os.listdir(tmp_path)) == sorted({os.path.basename(staging), os.path.basename(previous)})
    else:
        assert (tmp_path / "rerun" / "marker.txt").read_text() == "previous"
        assert sorted(os.listdir(tmp_path)) == sorted({os.path.basename(staging), "rerun"})


@pytest.mark.parametrize("boundary", ["before the first rename", "after the first rename", "on the second rename"])
def test_an_interruption_around_either_rename_leaves_the_previous_output_at_rerun(tmp_path, monkeypatch, boundary):
    """Ctrl-C arrives immediately before the previous output is moved aside, immediately after it, or while the
    staging directory is renamed to the vacant destination: the previous output is at rerun/ when the interruption
    propagates, the new output stays in its staging directory and nothing else is left."""
    monkeypatch.setattr(runner, "RERUN", tmp_path / "rerun")
    runner.in_rerun("first", _publish("previous"))
    real_rename = os.rename

    def rename(src, dst):
        first = os.path.basename(str(dst)).endswith("-old")
        if boundary == "before the first rename" and first:
            raise KeyboardInterrupt
        if boundary == "on the second rename" and not first and not os.path.basename(str(src)).endswith("-old"):
            raise KeyboardInterrupt
        real_rename(src, dst)
        if boundary == "after the first rename" and first:
            raise KeyboardInterrupt
    monkeypatch.setattr(os, "rename", rename)
    with pytest.raises(KeyboardInterrupt):
        runner.in_rerun("second", _publish("new"))
    assert (tmp_path / "rerun" / "marker.txt").read_text() == "previous"
    (staging,) = [name for name in os.listdir(tmp_path) if name != "rerun"]
    assert not staging.endswith("-old")
    assert (tmp_path / staging / "marker.txt").read_text() == "new"
