"""Saved state-nonlinear reference tables and their manifests, on a two-step reference: the round trip, refusal of
invalid or mismatched files."""
from pathlib import Path
import copy
import json
import os

import numpy as np
import pytest

from mvfbsdej import state_nonlinear as SN
from experiments.state_nonlinear import reference_io as RIO
from mvfbsdej.methods import tabulated_euler as TE

N, TAU = 2, 0.5


@pytest.fixture(scope="module")
def ref():
    cfg = TE.ReferenceConfig(dx=0.5, L=2.0, Q=8, tail_tol=1e-14, root_tol=1e-12)
    return TE.build_reference(dict(SN.DEFAULT), N, TAU, cfg, family=SN.family(SN.DEFAULT))


def _bytes(path):
    return [Path(p).read_bytes() for p in (path, path[:-4] + ".json")]


def test_round_trip_keeps_the_fields_and_the_exact_terminal_function(ref, tmp_path):
    """Reloaded fields equal the built ones at off-grid states and the terminal field is the exact g."""
    path = str(tmp_path / "ref.npz")
    RIO.save_reference(ref, path)
    xs = np.linspace(-3.5, 3.5, 71) + 0.0037
    g = SN.family(ref.p).g
    back = RIO.load_reference(path)
    assert all(np.array_equal(ref.fields[i](xs), back.fields[i](xs)) for i in range(N + 1))
    assert np.array_equal(back.fields[N](xs), g(xs))
    sim = back.simulate(np.array([[0.3, -0.2]]), np.array([[0.5, -0.5]]), np.array([0.4]))
    assert np.array_equal(sim["Y"][:, N], g(sim["X"][:, N]))


def test_invalid_metadata_leaves_the_previous_pair_and_writes_nothing_new(ref, tmp_path):
    path = str(tmp_path / "ref.npz")
    RIO.save_reference(ref, path)
    before = _bytes(path)
    bad = copy.copy(ref)
    bad.diagnostics = dict(ref.diagnostics, max_abs_F=float("nan"))
    with pytest.raises(ValueError):
        RIO.save_reference(bad, path)
    assert _bytes(path) == before
    fresh = str(tmp_path / "fresh.npz")
    with pytest.raises(ValueError):
        RIO.save_reference(bad, fresh)
    assert not os.path.exists(fresh) and not os.path.exists(fresh[:-4] + ".json")


def test_tables_that_do_not_match_the_manifest_grid_shape_or_horizon_are_refused(ref, tmp_path):
    path = str(tmp_path / "ref.npz")
    manifest = RIO.save_reference(ref, path)
    cfg = manifest["config"]
    for change, message in ((dict(N=N + 1), "table shapes"), (dict(tau=1.0 / (N + 1)), "span the horizon"),
                            (dict(config=dict(cfg, dx=cfg["dx"] / 2)), "table shapes"),
                            (dict(config=dict(cfg, L=cfg["L"] + cfg["dx"])), "table shapes")):
        with open(path[:-4] + ".json", "w", encoding="utf-8") as fh:
            json.dump(dict(manifest, **change), fh)
        with pytest.raises(RuntimeError, match=message):
            RIO.load_reference(path)
