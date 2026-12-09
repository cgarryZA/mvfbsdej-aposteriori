"""Tests for strict result-file reading and writing, and for the preservation of the last successful write."""
import re

import numpy as np
import pytest

from experiments.common import results_io


def test_json_round_trips_nested_values_with_their_types(tmp_path):
    payload = {"run": {"f32": np.float32(1.5), "i64": np.int64(3), "b": np.bool_(True), "m": 0.25,
                       "undefined": results_io.finite_or_none(float("nan"))},
               "rows": [{"n": 7}, [1, 2.5]]}
    p = tmp_path / "a" / "b" / "r.json"
    results_io.write_json(p, payload)
    got = results_io.read_json(str(p))
    assert got == {"run": {"f32": 1.5, "i64": 3, "b": True, "m": 0.25, "undefined": None},
                   "rows": [{"n": 7}, [1, 2.5]]}
    run = got["run"]
    assert isinstance(run["f32"], float) and isinstance(run["i64"], int) and run["b"] is True
    assert sorted(q.name for q in p.parent.iterdir()) == ["r.json"]


def test_non_finite_measurement_is_rejected_and_the_destination_survives(tmp_path):
    p = tmp_path / "r.json"
    results_io.write_json(p, {"x": 1})
    before = p.read_bytes()
    with pytest.raises(ValueError):
        results_io.write_json(p, {"rows": [{"Dpi": 1.0}, {"s": {"m<n": (np.float64("inf"), 0.5)}}]})
    assert p.read_bytes() == before
    assert [q.name for q in tmp_path.iterdir()] == ["r.json"]


def test_write_rejects_arrays_and_nonstring_keys_and_preserves_the_destination(tmp_path):
    p = tmp_path / "r.json"
    results_io.write_json(p, {"x": 1})
    before = p.read_bytes()
    for payload in ({"metric": np.array([1.0, 2.0])}, {"band_per_grid": {2: [0.4, 0.9]}}):
        with pytest.raises(TypeError):
            results_io.write_json(p, payload)
    assert p.read_bytes() == before
    assert [q.name for q in tmp_path.iterdir()] == ["r.json"]


@pytest.mark.parametrize("text, token", [('{"a": NaN}', "NaN"), ('{"a": [Infinity]}', "Infinity"),
                                         ('{"a": -Infinity}', "-Infinity"), ('{"a": 1e400}', "1e400")])
def test_read_json_rejects_what_write_json_cannot_write(tmp_path, text, token):
    path = tmp_path / "x.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(f"{path}: ") + ".*" + re.escape(token)):
        results_io.read_json(str(path))


def test_read_json_rejects_a_repeated_key_in_a_nested_object(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('{"outer": {"cells": {"0_0": 1, "0_0": 2}}}', encoding="utf-8")
    with pytest.raises(ValueError) as error:
        results_io.read_json(str(path))
    assert str(path) in str(error.value) and "0_0" in str(error.value)


def test_failed_text_write_keeps_the_previous_bytes_and_leaves_no_staging_file(tmp_path):
    p = tmp_path / "t.txt"
    results_io.write_text(p, "a\nb – c\n")
    before = p.read_bytes()
    assert before == "a\nb – c\n".encode("utf-8")
    with pytest.raises(UnicodeEncodeError):
        results_io.write_text(p, "x\ud800")
    assert p.read_bytes() == before
    assert [q.name for q in tmp_path.iterdir()] == ["t.txt"]


@pytest.mark.parametrize("compressed", [False, True])
def test_failed_archive_write_keeps_the_previous_archive_and_leaves_no_staging_file(tmp_path, compressed):
    p = tmp_path / "e.npz"
    results_io.write_npz(str(p), {"a": np.arange(3.0)}, compressed=compressed)
    with np.load(p) as back:
        assert back.files == ["a"] and np.array_equal(back["a"], np.arange(3.0))
    before = p.read_bytes()
    with pytest.raises(ValueError):
        results_io.write_npz(str(p), {"a": np.array([3, 4]), "b": [[1], [2, 3]]}, compressed=compressed)
    assert p.read_bytes() == before
    assert [q.name for q in tmp_path.iterdir()] == ["e.npz"]
