"""Saving and loading of the state-nonlinear reference tables: the NPZ file, its manifest and the checks of a loaded
reference against its manifest."""
from dataclasses import asdict

import numpy as np

from mvfbsdej.methods.tabulated_euler import Reference, ReferenceConfig
from mvfbsdej.state_nonlinear import family

from ..common.results_io import read_json, write_json, write_npz


def save_reference(ref, path_npz):
    """Write the tables at path_npz and, beside them, a manifest of their configuration, coefficients, N, tau and
    diagnostics; return the manifest. The manifest is written first, so invalid metadata raises before either file
    is replaced."""
    manifest = dict(config=asdict(ref.cfg), params=ref.p, N=ref.N, tau=ref.tau, diagnostics=ref.diagnostics)
    write_json(path_npz[:-4] + ".json", manifest, indent=1)
    write_npz(path_npz, dict(x=ref.x, v=ref.v, z=ref.z, u=ref.u, A=ref.A, Bp=ref.Bp, Bm=ref.Bm))
    return manifest


def load_reference(path_npz):
    """The reference saved at path_npz, after checking its tables against the grid, N and tau of its manifest. The
    coefficient family is the one named by the manifest's params."""
    m = read_json(path_npz[:-4] + ".json")
    cfg, N, tau = ReferenceConfig(**m["config"]), int(m["N"]), float(m["tau"])
    with np.load(path_npz) as archive:
        d = {k: archive[k] for k in ("x", "v", "z", "u", "A", "Bp", "Bm")}
    M = int(round(2 * cfg.L / cfg.dx))
    shapes = dict(x=(M + 1,), v=(N + 1, M + 1), z=(N, M + 1), u=(N, M + 1), A=(N + 1,), Bp=(N + 1,), Bm=(N + 1,))
    bad = [f"{k} {d[k].shape} != {s}" for k, s in shapes.items() if d[k].shape != s]
    if bad:
        raise RuntimeError(f"{path_npz}: table shapes do not match its manifest: {'; '.join(bad)}")
    if not np.array_equal(d["x"], np.linspace(-cfg.L, cfg.L, M + 1)):
        raise RuntimeError(f"{path_npz}: state grid is not the grid of dx={cfg.dx}, L={cfg.L} in its manifest")
    if abs(N * tau - float(m["params"]["T"])) > 1e-12:
        raise RuntimeError(f"{path_npz}: N={N}, tau={tau} do not span the horizon T={m['params']['T']}")
    return Reference(m["params"], N, tau, cfg, d["x"], d["v"], d["z"], d["u"], d["A"], d["Bp"], d["Bm"],
                     m["diagnostics"], family=family(m["params"]))
