"""State-nonlinear scoring that depends on the reference: the driving values shared by the model and the reference,
and the four error components with the terminal reference martingale on a worked sum."""
import types

import numpy as np
import pytest

from experiments.state_nonlinear import study as S
from mvfbsdej.methods import split_sample
from experiments.state_nonlinear import reference_io
from experiments.common import cohort_runs
from mvfbsdej import state_nonlinear as SN
from mvfbsdej.methods import tabulated_euler as TE


def test_model_and_reference_receive_the_same_float32_rounded_draws(tmp_path):
    """On three steps of mesh 1/3, which no float32 holds exactly, the model batch, the batch of the scored
    reference and the reference's own driving arrays carry the same float32-rounded Brownian, compensated jump and
    initial values, and those differ from the unrounded draws."""
    N, tau, n, seed = 3, 1 / 3, 6, 12345
    p = dict(SN.DEFAULT)
    cfg = TE.ReferenceConfig(dx=1.0, L=2.0, Q=8, tail_tol=1e-14, root_tol=1e-12)
    ref = TE.build_reference(p, N, tau, cfg, family=SN.family(p))
    reference_io.save_reference(ref, str(tmp_path / "ref.npz"))
    adapter = S.StateNonlinearCohort(reference_io.load_reference(str(tmp_path / "ref.npz")), N=N)
    md = adapter.make_model_batch(seed, n)
    md_scored, exact = adapter.make_batch(seed, n)

    rng = np.random.default_rng(seed)
    raw = dict(dW=rng.normal(0.0, np.sqrt(tau), size=(n, N)),
               dNc=rng.poisson(p["nu1"] * tau, size=(n, N)) - p["nu1"] * tau,
               x0=p["x0_mean"] + p["x0_std"] * rng.normal(size=n))
    for name, values in raw.items():
        rounded = values.astype(np.float32).astype(np.float64)
        assert not np.array_equal(rounded, values)
        for batch in (md, md_scored):
            assert np.array_equal(getattr(batch, name).ravel(), rounded.ravel())
    assert np.array_equal(exact["dW"], md.dW.astype(np.float64))
    assert np.array_equal(exact["dNc"], md.dNc.astype(np.float64))
    assert np.array_equal(exact["X"][:, 0], md.x0.astype(np.float64))
    assert exact["X"].shape == (n, N + 1) and np.all(exact["M"][:, 0] == 0)


def test_error_components_and_the_terminal_reference_martingale_sum_to_D():
    """N = 2, tau = 1/2, jump intensity 3, two copies of the candidate X = (0, 2, 0), Y = (1, 0, 0), Z = (1, 0),
    U = (0, 1) against an otherwise zero reference whose martingale is (0, 2, 1) on one path and its negative on the
    other: the X, Y, Z, U and terminal M contributions are 4, 1, 1/2, 3/2 and 1, so D = 8 by both routes."""
    N, tau = 2, 0.5
    p = dict(SN.DEFAULT, nu1=3.0)
    twice = lambda row: np.array([row, row], dtype=float)
    cand = split_sample.Candidate(twice([0, 2, 0]), twice([1, 0, 0]), twice([1, 0]), twice([0, 1]))
    M = np.array([[0.0, 2.0, 1.0], [0.0, -2.0, -1.0]])
    exact = dict(X=np.zeros((2, 3)), Y=np.zeros((2, 3)), Z=np.zeros((2, 2)), U=np.zeros((2, 2)), M=M)
    assert SN.true_D(cand, exact, types.SimpleNamespace(N=N, tau=tau, params=p)) == pytest.approx(8.0, rel=1e-14)

    comp = S._components(cand, exact, p, tau)
    assert comp == pytest.approx(dict(D_X=4.0, D_Y=1.0, D_Z=0.5, D_U=1.5), rel=1e-14)
    floor = float(np.mean(M[:, N] ** 2))
    assert floor == 1.0 and S._D_pi(comp, floor) == pytest.approx(8.0, rel=1e-14)


def test_training_loading_rollout_and_estimator_scoring_need_no_reference(tmp_path):
    """Without reference tables, one training update, a checkpoint reload, a rollout and the estimator succeed; only
    the reference-building route needs the tables."""
    adapter = S.StateNonlinearCohort(N=1, hidden=4, layers=1, batch=4)
    cohort_runs.train_cohort(adapter, [0], [1], str(tmp_path), "cpu")
    net = cohort_runs.load_cell(adapter, str(tmp_path), "cpu", budget=1, seed=0)
    md = adapter.make_model_batch(9, 2)
    ev = adapter.evaluation
    ch = ev.score_E(ev.rollout(net, md, split_sample.no_pilot_stats()), split_sample.no_pilot_stats(), md)
    # The rollout starts at x0 and steps X with the scheme's own forward map, so the forward channels vanish up to
    # round-off and E_pi is carried by the backward channels of the barely trained net.
    assert ch["E_X0"] == 0.0 and ch["E_CX"] < 1e-12
    assert ch["E_YT"] > 0 and ch["E_CY"] > 0
    assert ch["E_pi"] == pytest.approx(ch["E_X0"] + ch["E_YT"] + ch["E_CX"] + ch["E_CY"], rel=1e-15)
    with pytest.raises(ValueError, match="no reference tables"):
        adapter.make_batch(9, 2)


@pytest.mark.slow
def test_rescoring_a_legacy_index_leaves_the_training_batch_unknown(tmp_path):
    """Two seeds, budgets 0 and 1, training batch 8. A modern index keeps its recorded batch in the result and refuses a
    rescore adapter with batch 64. With only _config.training removed (the published layout) rescoring the same
    checkpoints with batch 8 or 64 records no training batch: neither request establishes the historical one."""
    import os
    from experiments.common.cohort_runs import scores_path
    import shutil
    from experiments.common import results_io
    coarse = dict(N=10, batch=8, B_B=200, seeds=[0, 1], budgets=[0, 1],
                  reference={"dx": 0.1, "L": 10.0, "Q": 16, "tail_tol": 1e-14, "root_tol": 1e-12},
                  finer={"dx": 0.05, "L": 10.0, "Q": 16, "tail_tol": 1e-16, "root_tol": 1e-13},
                  ladder={"dx": [{"dx": 0.2, "L": 10.0, "Q": 16}, {"dx": 0.1, "L": 10.0, "Q": 16}]},
                  validation_paths=200, projection_tol=1e-4)
    settings = dict(S.PAPER, **coarse)
    modern = tmp_path / "modern"
    S.compute(settings, modern)
    S.train(settings, modern, "cpu")
    S.score(settings, modern, modern, "cpu")
    assert results_io.read_json(modern / S.RESULT)["_config"]["batch"] == 8
    with pytest.raises(ValueError, match="training settings"):
        S.score(dict(settings, batch=64), tmp_path / "refused", modern, "cpu")

    legacy = tmp_path / "legacy"
    shutil.copytree(modern, legacy)
    index_path = os.path.join(cohort_runs.cohort_path(legacy, "state_nonlinear"), "checkpoints.json")
    index = results_io.read_json(index_path)
    del index["_config"]["training"]
    results_io.write_json(index_path, index)
    scores = []
    for batch in (8, 64):
        out = tmp_path / f"rescored_{batch}"
        S.score(dict(settings, batch=batch), out, legacy, "cpu")
        payload = results_io.read_json(out / S.RESULT)
        assert "batch" not in payload["_config"]
        art = results_io.read_json(scores_path(out, "state_nonlinear"))
        scores.append([(r["E_pi_plugin"], r["D_pi"]) for r in art["rows"]])
    assert scores[0] == scores[1]
