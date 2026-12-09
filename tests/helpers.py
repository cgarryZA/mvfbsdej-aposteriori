"""Helpers shared by several test modules."""
import json
from pathlib import Path

import numpy as np


def files_under(d):
    """The sorted POSIX paths, relative to d, of every file under d; empty when d does not exist."""
    d = Path(d)
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()) if d.exists() else []


PREVIOUS = b'{"previous": true}'


def previous_result(path):
    """Write the stand-in PREVIOUS for an earlier successful result at path, creating its directory, and return path;
    a refused run must leave path holding exactly PREVIOUS."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PREVIOUS)
    return path


def edit_json(path, change):
    """Load the JSON file at path, apply change to the document in place, and write it back."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    change(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")


def feature_mark_engine_epi(p, ex, chi, N, tau):
    """E_pi of the exact feature-mark tuple ex through the bundled estimator's linear model and generic residuals.

    The exact U-coefficients are u_i chi, so the jump integrals are u_i (chi . S_i) and (h0 - beta1 u_i)(chi . S_i):
    the scalar engine reads them with U = u_i against the compensated increment chi . S_i, under the law path m."""
    from fbsdej_certify import estimator as EST
    u = ex["ucoef"] @ chi / (chi @ chi)
    # The projection round trip is exact up to a few ulps of the largest coefficient.
    ulps = 8 * np.finfo(float).eps * np.abs(ex["ucoef"]).max()
    assert np.allclose(ex["ucoef"], u[:, None] * chi[None, :], rtol=0, atol=ulps)
    n = ex["X"].shape[0]
    return EST.certify(EST.linear_model(p), ex["X"], ex["Y"], ex["Z"], np.broadcast_to(u, (n, N)),
                       np.zeros((n, N + 1)), ex["dW"], ex["S"] @ chi, tau, N, xi0=ex["X"][:, 0], law=ex["m"])["Epi"]


def tiny_linear_cohort(**kw):
    """A neural cohort of the linear benchmark small enough to train in a moment: four time steps, one hidden layer
    of width 4 and minibatches of 8 paths. Its width and depth are not the defaults, so a reader that fell back to
    an adapter's defaults would be caught."""
    from experiments.linear.cohorts import NeuralLinearCohort
    return NeuralLinearCohort(N=4, hidden=4, layers=1, batch=8, **kw)
